"""Swing-trade options planner: concrete candidates for the user's strategies.

Strategies: long calls, long puts, covered calls, and vertical spreads (debit
and credit), for positions held for weeks. Pure math, no I/O and no LLM, like
``options_metrics``. The planner only proposes listed strikes with a two-sided
market. Every candidate is priced at the bid/ask mid and checked for
impossible prices: a debit or credit <= 0 or >= the spread width is rejected,
since that is what stale off-hours quotes produce.

Strike placement is anchored on the expected move (ATM straddle mid):
* long call / long put: at the money; breakeven compared with the expected move
* covered call: first strike at or beyond the upper expected-move bound
* debit spreads: long at the money, short near the expected-move target
* credit spreads: short strike beyond the expected move, ~2%-of-spot width

Thresholds (expiry window, open interest, spread width...) come from
``SwingSettings``; the defaults are listed below.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import pandas as pd

from .options_metrics import _clean, atm_strike, bs_greeks
from .swing_settings import DEFAULTS as _D, SwingSettings

PLAN_DTE_RANGE = (_D.plan_dte_min, _D.plan_dte_max)  # holding period of weeks
PLAN_DTE_TARGET = _D.plan_dte_target
MIN_OI = _D.min_open_interest
WIDE_SPREAD = _D.wide_spread_pct / 100.0             # bid/ask above this share of mid = thin
CREDIT_WIDTH_PCT = _D.credit_width_pct / 100.0       # credit-spread width as a share of spot


def pick_plan_expiration(expirations: list[str], today: dt.date,
                         st: SwingSettings = _D) -> tuple[str, int] | None:
    """Listed expiry closest to the target DTE inside the window (default 45
    inside 21-60); else the one closest to the target."""
    dated = []
    for e in expirations:
        try:
            d = dt.datetime.strptime(e, "%Y-%m-%d").date()
        except ValueError:
            continue
        if (d - today).days >= 1:
            dated.append((e, (d - today).days))
    if not dated:
        return None
    lo, hi = st.plan_dte_min, st.plan_dte_max
    inside = [x for x in dated if lo <= x[1] <= hi]
    return min(inside or dated, key=lambda x: abs(x[1] - st.plan_dte_target))


@dataclass
class Leg:
    strike: float
    bid: float
    ask: float
    mid: float | None     # None = no two-sided market
    iv: float | None
    oi: float
    thin: bool


def _leg(df: pd.DataFrame, strike: float, st: SwingSettings = _D) -> Leg | None:
    rows = df[df["strike"] == strike]
    if rows.empty:
        return None
    r = rows.iloc[0]
    bid, ask = float(r.get("bid") or 0), float(r.get("ask") or 0)
    mid = (bid + ask) / 2 if bid > 0 and ask > 0 and ask >= bid else None
    iv = r.get("impliedVolatility")
    iv = float(iv) if iv is not None and pd.notna(iv) and iv > 0 else None
    thin = (mid is None or (ask - bid) > st.wide_spread_pct / 100.0 * mid
            or float(r.get("openInterest") or 0) < st.min_open_interest)
    return Leg(strike, bid, ask, mid, iv, float(r.get("openInterest") or 0), thin)


def _strike_at_or_above(strikes: list[float], x: float) -> float | None:
    above = [k for k in strikes if k >= x]
    return min(above) if above else None


def _strike_at_or_below(strikes: list[float], x: float) -> float | None:
    below = [k for k in strikes if k <= x]
    return max(below) if below else None


def _nearest(strikes: list[float], x: float, exclude: float | None = None) -> float | None:
    pool = [k for k in strikes if k != exclude]
    return min(pool, key=lambda k: abs(k - x)) if pool else None


@dataclass
class Candidate:
    strategy: str
    legs: str
    ok: bool
    numbers: dict = field(default_factory=dict)
    note: str = ""


@dataclass
class TradePlan:
    expiration: str
    dte: int
    spot: float
    exp_move: float | None
    candidates: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


def _greeks(leg: Leg, spot: float, dte: int, is_call: bool) -> dict:
    return bs_greeks(spot, leg.strike, leg.iv, dte / 365.0, is_call) if leg.iv else {}


def _long_option(chain: pd.DataFrame, k: float, spot: float, dte: int, em: float,
                 is_call: bool, st: SwingSettings = _D) -> Candidate:
    name = "Long call" if is_call else "Long put"
    leg = _leg(chain, k, st)
    label = f"Buy {k:g} {'call' if is_call else 'put'}"
    if leg is None or leg.mid is None or leg.mid <= 0:
        return Candidate(name, label, False, note="no two-sided quote")
    be = k + leg.mid if is_call else k - leg.mid
    need = (be - spot) if is_call else (spot - be)
    g = _greeks(leg, spot, dte, is_call)
    intrinsic = max(spot - k, 0) if is_call else max(k - spot, 0)
    nums = {
        "premium": leg.mid, "breakeven": be,
        "move_to_breakeven": need, "breakeven_vs_em": need / em if em else None,
        "delta": g.get("delta"),
        "theta_pct_day": abs(g["theta_day"]) / leg.mid if g.get("theta_day") else None,
        "time_value_pct": (leg.mid - intrinsic) / leg.mid,
    }
    return Candidate(name, label, True, nums, "thin market" if leg.thin else "")


def _covered_call(calls: pd.DataFrame, strikes: list[float], spot: float, dte: int,
                  em: float, st: SwingSettings = _D) -> Candidate:
    k = _strike_at_or_above(strikes, spot + em)
    if k is None:
        return Candidate("Covered call", "-", False, note="no strike beyond the expected move")
    leg = _leg(calls, k, st)
    label = f"Own 100 shares, sell {k:g} call"
    if leg is None or leg.mid is None or leg.mid <= 0:
        return Candidate("Covered call", label, False, note="no two-sided quote")
    g = _greeks(leg, spot, dte, True)
    nums = {
        "premium": leg.mid, "bid": leg.bid,
        "static_return": leg.mid / spot,
        "annualized": leg.mid / spot * 365.0 / dte,
        "if_called_return": (k - spot + leg.mid) / spot,
        "downside_cushion": leg.mid / spot,
        "delta": g.get("delta"),
    }
    return Candidate("Covered call", label, True, nums, "thin market" if leg.thin else "")


def _vertical(chain: pd.DataFrame, k_long: float, k_short: float, is_call: bool,
              credit: bool, name: str, spot: float, dte: int,
              st: SwingSettings = _D) -> Candidate:
    typ = "call" if is_call else "put"
    label = f"Buy {k_long:g} {typ} / sell {k_short:g} {typ}"
    lg, sh = _leg(chain, k_long, st), _leg(chain, k_short, st)
    if not lg or not sh or lg.mid is None or sh.mid is None:
        return Candidate(name, label, False, note="no two-sided quote on a leg")
    width = abs(k_short - k_long)
    price = (sh.mid - lg.mid) if credit else (lg.mid - sh.mid)
    if not (0 < price < width):
        return Candidate(name, label, False,
                         note=f"impossible {'credit' if credit else 'debit'} {price:.2f} for width {width:g} (stale quotes?)")
    if credit:
        max_profit, max_loss = price, width - price
        be = (k_short + price) if is_call else (k_short - price)
    else:
        max_profit, max_loss = width - price, price
        be = (k_long + price) if is_call else (k_long - price)
    g = _greeks(sh, spot, dte, is_call)
    nums = {
        "credit" if credit else "debit": price, "width": width,
        "max_profit": max_profit, "max_loss": max_loss,
        "reward_to_risk": max_profit / max_loss, "breakeven": be,
        "short_delta": g.get("delta"),
    }
    if credit:
        nums["credit_pct_width"] = price / width
    return Candidate(name, label, True, nums, "thin market" if (lg.thin or sh.thin) else "")


def build_trade_plan(calls: pd.DataFrame, puts: pd.DataFrame, spot: float,
                     expiration: str, dte: int, exp_move: float | None,
                     today: dt.date, earnings: dt.date | None = None,
                     ex_dividend: dt.date | None = None,
                     settings: SwingSettings | None = None) -> TradePlan:
    st = settings or _D
    plan = TradePlan(expiration, dte, spot, exp_move)
    calls, puts = _clean(calls), _clean(puts)
    exp_date = dt.datetime.strptime(expiration, "%Y-%m-%d").date()

    if earnings and today <= earnings <= exp_date:
        plan.warnings.append(f"Earnings on {earnings} fall before this expiry: IV and the expected move include the earnings event.")
    if ex_dividend and today <= ex_dividend <= exp_date:
        plan.warnings.append(f"Ex-dividend on {ex_dividend} falls before this expiry: covered calls that are in the money may be assigned early.")

    if not exp_move or exp_move <= 0:
        plan.warnings.append("No expected move (ATM straddle had no usable quotes); no plan built.")
        return plan

    near = pd.concat([calls, puts])
    near = near[(near["strike"] - spot).abs() <= 2 * exp_move]
    if not near.empty and (near["bid"].fillna(0) <= 0).mean() > 0.5:
        plan.warnings.append("Most near-the-money quotes have no bid: the market is probably closed. Re-check prices at the open before trading.")

    cs = sorted(calls["strike"].unique().tolist())
    ps = sorted(puts["strike"].unique().tolist())
    k_atm_c, k_atm_p = atm_strike(calls, spot), atm_strike(puts, spot)
    w = st.credit_width_pct / 100.0 * spot

    plan.candidates.append(_long_option(calls, k_atm_c, spot, dte, exp_move, True, st))
    plan.candidates.append(_long_option(puts, k_atm_p, spot, dte, exp_move, False, st))
    plan.candidates.append(_covered_call(calls, cs, spot, dte, exp_move, st))

    k_up = _nearest([k for k in cs if k > k_atm_c], spot + exp_move)
    if k_up:
        plan.candidates.append(_vertical(calls, k_atm_c, k_up, True, False, "Bull call debit spread", spot, dte, st))
    k_dn = _nearest([k for k in ps if k < k_atm_p], spot - exp_move)
    if k_dn:
        plan.candidates.append(_vertical(puts, k_atm_p, k_dn, False, False, "Bear put debit spread", spot, dte, st))

    ks = _strike_at_or_below(ps, spot - exp_move)
    if ks:
        kl = _nearest([k for k in ps if k < ks], ks - w)
        if kl:
            plan.candidates.append(_vertical(puts, kl, ks, False, True, "Bull put credit spread", spot, dte, st))
    ks = _strike_at_or_above(cs, spot + exp_move)
    if ks:
        kl = _nearest([k for k in cs if k > ks], ks + w)
        if kl:
            plan.candidates.append(_vertical(calls, kl, ks, True, True, "Bear call credit spread", spot, dte, st))
    return plan


def _f(v, kind="num") -> str:
    if v is None:
        return "n/a"
    if kind == "pct":
        return f"{v * 100:.1f}%"
    if kind == "x":
        return f"{v:.2f}x"
    return f"{v:,.2f}"


_FIELDS = [
    ("premium", "premium", "num"), ("debit", "debit", "num"), ("credit", "credit", "num"),
    ("width", "width", "num"), ("breakeven", "breakeven", "num"),
    ("move_to_breakeven", "move to breakeven", "num"),
    ("breakeven_vs_em", "breakeven / expected move", "x"),
    ("max_profit", "max profit", "num"), ("max_loss", "max loss", "num"),
    ("reward_to_risk", "reward:risk", "x"), ("credit_pct_width", "credit / width", "pct"),
    ("static_return", "premium / spot", "pct"), ("annualized", "annualized", "pct"),
    ("if_called_return", "if called away", "pct"),
    ("delta", "delta", "num"), ("short_delta", "short-leg delta", "num"),
    ("theta_pct_day", "theta per day / premium", "pct"),
    ("time_value_pct", "time value / premium", "pct"),
]


def format_trade_plan_markdown(plan: TradePlan, symbol: str) -> str:
    em = plan.exp_move
    lines = [
        f"### Swing trade plan: {symbol} {plan.expiration} ({plan.dte} DTE)",
        f"Spot {plan.spot:,.2f}; expected move to expiry ±{_f(em)} "
        f"({_f(em / plan.spot if em else None, 'pct')}), from the ATM straddle mid. "
        f"Range {_f(plan.spot - em if em else None)} to {_f(plan.spot + em if em else None)}. "
        "Prices are bid/ask mids, per share (x100 per contract).",
    ]
    for w in plan.warnings:
        lines.append(f"- ⚠️ {w}")
    if plan.candidates:
        lines += ["", "| Strategy | Legs | Key numbers |", "|---|---|---|"]
    for c in plan.candidates:
        if not c.ok:
            lines.append(f"| {c.strategy} | {c.legs} | not available: {c.note} |")
            continue
        nums = "; ".join(f"{label} {_f(c.numbers[k], kind)}" for k, label, kind in _FIELDS
                         if k in c.numbers and c.numbers[k] is not None)
        if c.note:
            nums += f"; ⚠️ {c.note}"
        lines.append(f"| {c.strategy} | {c.legs} | {nums} |")
    lines.append("")
    lines.append("_Covered-call returns assume 100 shares bought at spot; your cost basis will differ._")
    return "\n".join(lines)
