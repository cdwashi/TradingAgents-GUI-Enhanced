"""Deterministic options-chain metrics.

Pure computation: every function takes plain pandas DataFrames / floats and
returns numbers. No network, no LLM — the analyst agent receives a finished
summary table and never does math on the raw chain. Keep it that way: these
values are unit-tested against hand-checked fixtures, prompt output is not.

Expected input schema (one row per contract, yfinance option_chain shape):
    strike, lastPrice, bid, ask, volume, openInterest, impliedVolatility
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

# yfinance leaves volume/openInterest as NaN for untraded contracts.
_NUM_COLS = ["strike", "lastPrice", "bid", "ask", "volume", "openInterest",
             "impliedVolatility"]


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in _NUM_COLS:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    out["volume"] = out.get("volume", 0)
    out = out.dropna(subset=["strike"])
    out["volume"] = out["volume"].fillna(0)
    out["openInterest"] = out.get("openInterest", 0)
    out["openInterest"] = out["openInterest"].fillna(0)
    return out


def _mid(row: pd.Series) -> float:
    """Contract mid price; falls back to lastPrice when the book is empty."""
    bid = row.get("bid") or 0.0
    ask = row.get("ask") or 0.0
    if bid > 0 and ask > 0 and ask >= bid:
        return (bid + ask) / 2.0
    last = row.get("lastPrice") or 0.0
    return float(last)


def put_call_ratios(calls: pd.DataFrame, puts: pd.DataFrame) -> dict:
    """Volume and open-interest put/call ratios. inf-safe: returns None when
    the denominator is zero."""
    calls, puts = _clean(calls), _clean(puts)
    cv, pv = calls["volume"].sum(), puts["volume"].sum()
    coi, poi = calls["openInterest"].sum(), puts["openInterest"].sum()
    return {
        "volume_pcr": (pv / cv) if cv > 0 else None,
        "oi_pcr": (poi / coi) if coi > 0 else None,
        "call_volume": int(cv), "put_volume": int(pv),
        "call_oi": int(coi), "put_oi": int(poi),
    }


def atm_strike(calls: pd.DataFrame, spot: float) -> float:
    """Listed strike nearest to spot."""
    calls = _clean(calls)
    idx = (calls["strike"] - spot).abs().idxmin()
    return float(calls.loc[idx, "strike"])


def atm_iv(calls: pd.DataFrame, puts: pd.DataFrame, spot: float) -> dict:
    """ATM implied volatility: call, put, and their mean, at the strike
    nearest spot. yfinance IVs are decimals (0.35 = 35%)."""
    k = atm_strike(calls, spot)
    calls, puts = _clean(calls), _clean(puts)
    civ_rows = calls.loc[calls["strike"] == k, "impliedVolatility"]
    piv_rows = puts.loc[puts["strike"] == k, "impliedVolatility"]
    civ = float(civ_rows.iloc[0]) if len(civ_rows) and not math.isnan(civ_rows.iloc[0]) else None
    piv = float(piv_rows.iloc[0]) if len(piv_rows) and not math.isnan(piv_rows.iloc[0]) else None
    both = [v for v in (civ, piv) if v is not None]
    return {"strike": k, "call_iv": civ, "put_iv": piv,
            "mean_iv": (sum(both) / len(both)) if both else None}


def iv_skew(calls: pd.DataFrame, puts: pd.DataFrame, spot: float,
            pct: float = 0.05) -> dict:
    """Simple moneyness skew: IV(put ~pct below spot) − IV(call ~pct above
    spot). Positive = downside protection bid up (typical equity skew);
    unusually high = crash hedging demand."""
    calls, puts = _clean(calls), _clean(puts)
    lo, hi = spot * (1 - pct), spot * (1 + pct)

    def _iv_near(df: pd.DataFrame, target: float) -> float | None:
        if df.empty:
            return None
        idx = (df["strike"] - target).abs().idxmin()
        v = df.loc[idx, "impliedVolatility"]
        return None if pd.isna(v) else float(v)

    put_iv = _iv_near(puts, lo)
    call_iv = _iv_near(calls, hi)
    skew = (put_iv - call_iv) if (put_iv is not None and call_iv is not None) else None
    return {"otm_put_iv": put_iv, "otm_call_iv": call_iv, "skew": skew,
            "put_strike_target": lo, "call_strike_target": hi}


def expected_move(calls: pd.DataFrame, puts: pd.DataFrame, spot: float) -> dict:
    """Expected move to expiration from the ATM straddle mid price.
    Rule of thumb: straddle mid ≈ 1-sigma move the market is pricing."""
    k = atm_strike(calls, spot)
    calls, puts = _clean(calls), _clean(puts)
    call_rows = calls[calls["strike"] == k]
    put_rows = puts[puts["strike"] == k]
    if call_rows.empty or put_rows.empty:
        return {"strike": k, "straddle_mid": None, "expected_move_abs": None,
                "expected_move_pct": None}
    straddle = _mid(call_rows.iloc[0]) + _mid(put_rows.iloc[0])
    return {
        "strike": k,
        "straddle_mid": straddle,
        "expected_move_abs": straddle,
        "expected_move_pct": (straddle / spot) if spot > 0 else None,
    }


def max_pain(calls: pd.DataFrame, puts: pd.DataFrame) -> float | None:
    """Strike that minimises total intrinsic value paid to option holders at
    expiration (sum over open interest). Classic 'max pain' pin candidate."""
    calls, puts = _clean(calls), _clean(puts)
    strikes = sorted(set(calls["strike"]).union(set(puts["strike"])))
    if not strikes:
        return None
    best_k, best_pay = None, None
    for k in strikes:
        call_pay = ((k - calls["strike"]).clip(lower=0) * calls["openInterest"]).sum()
        put_pay = ((puts["strike"] - k).clip(lower=0) * puts["openInterest"]).sum()
        total = call_pay + put_pay
        if best_pay is None or total < best_pay:
            best_pay, best_k = total, k
    return float(best_k)


def oi_walls(calls: pd.DataFrame, puts: pd.DataFrame, top: int = 3) -> dict:
    """Top open-interest strikes each side — support/resistance magnets."""
    calls, puts = _clean(calls), _clean(puts)

    def _top(df: pd.DataFrame) -> list[dict]:
        d = df.nlargest(top, "openInterest")
        return [{"strike": float(r["strike"]), "oi": int(r["openInterest"])}
                for _, r in d.iterrows() if r["openInterest"] > 0]

    return {"call_walls": _top(calls), "put_walls": _top(puts)}


# --------------------------------------------------------------------------
# Black-Scholes greeks for the ATM contracts (r=0, q=0 — fine at this
# granularity; the report labels them as approximations).
# --------------------------------------------------------------------------

def _norm_pdf(x: float) -> float:
    return math.exp(-x * x / 2.0) / math.sqrt(2.0 * math.pi)


def _norm_cdf(x: float) -> float:
    return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0


def bs_greeks(spot: float, strike: float, iv: float, t_years: float,
              is_call: bool) -> dict:
    """Black-Scholes delta/gamma/theta/vega with r=q=0.
    theta is per calendar day; vega per 1 vol point (0.01)."""
    if spot <= 0 or strike <= 0 or iv is None or iv <= 0 or t_years <= 0:
        return {"delta": None, "gamma": None, "theta_day": None, "vega": None}
    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (iv * iv / 2.0) * t_years) / (iv * sqrt_t)
    delta = _norm_cdf(d1) if is_call else _norm_cdf(d1) - 1.0
    gamma = _norm_pdf(d1) / (spot * iv * sqrt_t)
    theta_year = -(spot * _norm_pdf(d1) * iv) / (2.0 * sqrt_t)
    vega = spot * _norm_pdf(d1) * sqrt_t / 100.0
    return {"delta": delta, "gamma": gamma,
            "theta_day": theta_year / 365.0, "vega": vega}


@dataclass
class ChainMetrics:
    """Bundle of every metric for one expiration."""
    expiration: str
    spot: float
    days_to_exp: int
    pcr: dict = field(default_factory=dict)
    atm: dict = field(default_factory=dict)
    skew: dict = field(default_factory=dict)
    exp_move: dict = field(default_factory=dict)
    max_pain: float | None = None
    walls: dict = field(default_factory=dict)
    atm_call_greeks: dict = field(default_factory=dict)
    atm_put_greeks: dict = field(default_factory=dict)


def compute_chain_metrics(calls: pd.DataFrame, puts: pd.DataFrame, spot: float,
                          expiration: str, days_to_exp: int) -> ChainMetrics:
    """One call computes everything for a single expiration."""
    m = ChainMetrics(expiration=expiration, spot=spot, days_to_exp=days_to_exp)
    m.pcr = put_call_ratios(calls, puts)
    m.atm = atm_iv(calls, puts, spot)
    m.skew = iv_skew(calls, puts, spot)
    m.exp_move = expected_move(calls, puts, spot)
    m.max_pain = max_pain(calls, puts)
    m.walls = oi_walls(calls, puts)
    t = max(days_to_exp, 1) / 365.0
    k, iv = m.atm.get("strike"), m.atm.get("mean_iv")
    if k and iv:
        m.atm_call_greeks = bs_greeks(spot, k, iv, t, is_call=True)
        m.atm_put_greeks = bs_greeks(spot, k, iv, t, is_call=False)
    return m


def _fmt(v, pct=False, nd=2) -> str:
    if v is None:
        return "n/a"
    if pct:
        return f"{v * 100:.1f}%"
    return f"{v:,.{nd}f}"


def format_metrics_markdown(m: ChainMetrics, symbol: str) -> str:
    """Render one expiration's metrics as the markdown block the LLM reads."""
    walls_c = ", ".join(f"{w['strike']:g} ({w['oi']:,})" for w in m.walls.get("call_walls", [])) or "n/a"
    walls_p = ", ".join(f"{w['strike']:g} ({w['oi']:,})" for w in m.walls.get("put_walls", [])) or "n/a"
    g_c, g_p = m.atm_call_greeks, m.atm_put_greeks
    return f"""### {symbol} options — expiration {m.expiration} ({m.days_to_exp} days out), spot {_fmt(m.spot)}

| Metric | Value | Reading |
|---|---|---|
| Put/Call ratio (volume) | {_fmt(m.pcr.get('volume_pcr'))} | >1 bearish flow, <0.7 bullish flow |
| Put/Call ratio (open interest) | {_fmt(m.pcr.get('oi_pcr'))} | positioning balance |
| ATM strike | {_fmt(m.atm.get('strike'), nd=2)} | nearest listed to spot |
| ATM IV (mean of call/put) | {_fmt(m.atm.get('mean_iv'), pct=True)} | annualised implied volatility |
| IV skew (5% OTM put − call) | {_fmt(m.skew.get('skew'), pct=True)} | high = downside hedging demand |
| Expected move by expiry | ±{_fmt(m.exp_move.get('expected_move_abs'))} ({_fmt(m.exp_move.get('expected_move_pct'), pct=True)}) | ATM straddle pricing |
| Max pain | {_fmt(m.max_pain, nd=2)} | OI-weighted pin candidate |
| Call OI walls | {walls_c} | resistance magnets (strike (OI)) |
| Put OI walls | {walls_p} | support magnets (strike (OI)) |
| Volume calls / puts | {m.pcr.get('call_volume', 0):,} / {m.pcr.get('put_volume', 0):,} | today's traded contracts |
| OI calls / puts | {m.pcr.get('call_oi', 0):,} / {m.pcr.get('put_oi', 0):,} | open contracts |
| ATM call greeks | Δ {_fmt(g_c.get('delta'))}, Γ {_fmt(g_c.get('gamma'), nd=4)}, Θ/day {_fmt(g_c.get('theta_day'))}, vega {_fmt(g_c.get('vega'))} | BS approx, r=0 |
| ATM put greeks | Δ {_fmt(g_p.get('delta'))}, Γ {_fmt(g_p.get('gamma'), nd=4)}, Θ/day {_fmt(g_p.get('theta_day'))}, vega {_fmt(g_p.get('vega'))} | BS approx, r=0 |
"""
