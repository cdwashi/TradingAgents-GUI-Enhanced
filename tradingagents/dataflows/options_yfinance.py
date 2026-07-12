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

from .options_metrics import compute_chain_metrics, format_metrics_markdown
from .stockstats_utils import yf_retry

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
    for exp, dte in chosen:
        chain = yf_retry(lambda e=exp: ticker.option_chain(e))
        if chain is None or chain.calls.empty and chain.puts.empty:
            blocks.append(f"### {symbol} {exp}: empty chain returned")
            continue
        metrics = compute_chain_metrics(chain.calls, chain.puts, spot, exp, dte)
        blocks.append(format_metrics_markdown(metrics, symbol))

    header = (
        f"## Options market snapshot: {symbol}\n"
        f"As-of {now.strftime('%Y-%m-%d %H:%M UTC')} (live chain — options data "
        f"cannot be backdated; treat as current positioning even if the "
        f"analysis trade date differs). Spot: {spot:,.2f}.\n"
    )
    return header + "\n".join(blocks)
