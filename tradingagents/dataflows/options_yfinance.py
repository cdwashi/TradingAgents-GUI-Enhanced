"""yfinance vendor implementation for options-chain data.

Fetches the live chain, hands the raw frames to options_metrics (pure math),
and returns the finished markdown the analyst reads. yfinance serves LIVE
chains only — there is no historical options endpoint — so the report states
its as-of time explicitly instead of pretending to match a backtest date.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated

import yfinance as yf

import csv
import logging
import os

from .config import get_config
from .options_metrics import compute_chain_metrics, format_metrics_markdown
from .options_strategy import (build_trade_plan, format_trade_plan_markdown,
                               pick_plan_expiration)
from .stockstats_utils import yf_retry
from .utils import safe_ticker_component

logger = logging.getLogger(__name__)

# Near-dated expiration targets (days out). One near/medium/quarterly view
# gives the debate term-structure without dumping every listed expiry.
_TARGET_DTES = (14, 45, 90)
_MAX_EXPIRATIONS = 3


def _pick_expirations(expirations: list[str], today: datetime) -> list[tuple[str, int]]:
    """Choose up to three expirations nearest the target DTEs (deduped)."""
    dated = []
    for e in expirations:
        try:
            d = datetime.strptime(e, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        dte = (d - today).days
        if dte >= 0:
            dated.append((e, dte))
    if not dated:
        return []
    picked: list[tuple[str, int]] = []
    for target in _TARGET_DTES:
        best = min(dated, key=lambda t: abs(t[1] - target))
        if best not in picked:
            picked.append(best)
        if len(picked) >= _MAX_EXPIRATIONS:
            break
    return sorted(picked, key=lambda t: t[1])


def get_yfinance_options_chain(
    symbol: Annotated[str, "ticker symbol of the company"],
    expiration: Annotated[str, "optional expiration yyyy-mm-dd; empty = auto near/medium/quarterly"] = "",
) -> str:
    """Options-chain metrics summary for ``symbol``.

    Returns a markdown document with one metrics table per analysed
    expiration (put/call ratios, ATM IV, skew, expected move, max pain,
    OI walls, ATM greeks) — all computed deterministically.
    """
    symbol = str(symbol).strip().upper()
    ticker = yf.Ticker(symbol)

    expirations = yf_retry(lambda: list(ticker.options or []))
    if not expirations:
        return f"No listed options found for '{symbol}' (index/ETF symbols may need a different root)."

    # Spot: last close from a short history window (robust vs .info).
    hist = yf_retry(lambda: ticker.history(period="5d"))
    if hist is None or hist.empty:
        return f"Could not determine spot price for '{symbol}'."
    spot = float(hist["Close"].iloc[-1])

    now = datetime.now(timezone.utc)
    if expiration:
        try:
            d = datetime.strptime(expiration, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
            return f"Invalid expiration '{expiration}' — use yyyy-mm-dd or leave empty."
        if expiration not in expirations:
            listed = ", ".join(expirations[:12])
            return (f"Expiration '{expiration}' is not listed for {symbol}. "
                    f"Nearest listed: {listed}")
        chosen = [(expiration, max((d - now).days, 0))]
    else:
        chosen = _pick_expirations(expirations, now)

    blocks = []
    chains, metrics_by_exp = {}, {}
    for exp, dte in chosen:
        chain = yf_retry(lambda e=exp: ticker.option_chain(e))
        if chain is None or chain.calls.empty and chain.puts.empty:
            blocks.append(f"### {symbol} {exp}: empty chain returned")
            continue
        chains[exp] = chain
        metrics = compute_chain_metrics(chain.calls, chain.puts, spot, exp, dte)
        metrics_by_exp[exp] = metrics
        blocks.append(format_metrics_markdown(metrics, symbol))

    _append_iv_history(symbol, now, spot, metrics_by_exp.values())
    if not expiration:
        blocks.append(_trade_plan_block(ticker, symbol, expirations, spot, now,
                                        chains, metrics_by_exp))

    header = (
        f"## Options market snapshot: {symbol}\n"
        f"As-of {now.strftime('%Y-%m-%d %H:%M UTC')} (live chain — options data "
        f"cannot be backdated; treat as current positioning even if the "
        f"analysis trade date differs). Spot: {spot:,.2f}.\n"
    )
    return header + "\n".join(blocks)


def _event_dates(ticker) -> tuple:
    """(earnings, ex_dividend) dates from yfinance's calendar; None when unknown."""
    try:
        cal = ticker.calendar or {}
    except Exception:  # noqa: BLE001
        return None, None
    earn = cal.get("Earnings Date")
    if isinstance(earn, (list, tuple)):
        earn = earn[0] if earn else None
    return earn, cal.get("Ex-Dividend Date")


def _trade_plan_block(ticker, symbol, expirations, spot, now, chains, metrics_by_exp) -> str:
    """Swing trade plan for the expiry nearest the target DTE in settings. Never raises."""
    try:
        from .swing_settings import load as load_settings
        st = load_settings()
        picked = pick_plan_expiration(expirations, now.date(), st)
        if not picked:
            return ""
        exp, dte = picked
        chain = chains.get(exp) or yf_retry(lambda: ticker.option_chain(exp))
        metrics = metrics_by_exp.get(exp) or compute_chain_metrics(
            chain.calls, chain.puts, spot, exp, dte)
        earn, exdiv = _event_dates(ticker)
        dte = metrics.days_to_exp  # same DTE convention as the metrics tables
        plan = build_trade_plan(chain.calls, chain.puts, spot, exp, dte,
                                metrics.exp_move.get("expected_move_abs"),
                                now.date(), earn, exdiv, settings=st)
        return format_trade_plan_markdown(plan, symbol)
    except Exception as e:  # noqa: BLE001
        logger.warning("trade plan failed for %s: %s", symbol, e)
        return f"_Swing trade plan unavailable ({type(e).__name__})._"


_IV_FIELDS = ["date", "expiration", "dte", "spot", "atm_iv", "expected_move", "expected_move_pct"]


def _append_iv_history(symbol, now, spot, metrics_list) -> None:
    """Append today's ATM IV / expected move per expiry to iv_history/<SYM>.csv.

    Builds the IV history that IV rank/percentile and expected-move accuracy
    checks need later. One row per (date, expiration); reruns on the same day
    replace the earlier row. Never raises.
    """
    try:
        base = os.path.dirname(get_config()["data_cache_dir"].rstrip("/"))
        path = os.path.join(base, "iv_history", f"{safe_ticker_component(symbol)}.csv")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        today = now.strftime("%Y-%m-%d")
        rows = []
        if os.path.exists(path):
            with open(path, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        new = []
        for m in metrics_list:
            iv = (m.atm or {}).get("mean_iv")
            em = m.exp_move or {}
            new.append({"date": today, "expiration": m.expiration, "dte": m.days_to_exp,
                        "spot": round(spot, 4),
                        "atm_iv": "" if iv is None else round(iv, 6),
                        "expected_move": "" if em.get("expected_move_abs") is None else round(em["expected_move_abs"], 4),
                        "expected_move_pct": "" if em.get("expected_move_pct") is None else round(em["expected_move_pct"], 6)})
        keys = {(r["date"], r["expiration"]) for r in new}
        rows = [r for r in rows if (r.get("date"), r.get("expiration")) not in keys] + new
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=_IV_FIELDS)
            w.writeheader()
            w.writerows(rows)
    except Exception as e:  # noqa: BLE001
        logger.warning("IV history append failed for %s: %s", symbol, e)
