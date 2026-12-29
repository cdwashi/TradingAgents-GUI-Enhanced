"""yfinance data for the swing toolkit.

Uses its own cache of *split-adjusted but not dividend-adjusted* daily bars
(``auto_adjust=False`` -> the ``Close`` column). thinkorswim charts default to
that basis, while the shared ``load_ohlcv`` cache is dividend-adjusted, so the
shared loader is deliberately left alone.
"""

from __future__ import annotations

import logging
import os

import pandas as pd
import yfinance as yf

from .config import get_config
from .stockstats_utils import _clean_dataframe, yf_retry
from .swing_metrics import compute_swing_snapshot, format_swing_markdown
from .utils import safe_ticker_component

HISTORY_YEARS = 5
logger = logging.getLogger(__name__)


def load_split_adjusted(symbol: str, curr_date: str) -> pd.DataFrame:
    """Daily OHLCV up to and including ``curr_date`` (no look-ahead)."""
    safe = safe_ticker_component(symbol)
    cache_dir = get_config()["data_cache_dir"]
    os.makedirs(cache_dir, exist_ok=True)
    today = pd.Timestamp.today().normalize()
    start = (today - pd.DateOffset(years=HISTORY_YEARS)).strftime("%Y-%m-%d")
    end = (today + pd.Timedelta(days=1)).strftime("%Y-%m-%d")  # include today's bar
    path = os.path.join(cache_dir, f"{safe}-YFin-splitonly-{start}-{today:%Y-%m-%d}.csv")

    if os.path.exists(path):
        data = pd.read_csv(path, on_bad_lines="skip", encoding="utf-8")
    else:
        data = yf_retry(lambda: yf.download(
            symbol, start=start, end=end, multi_level_index=False,
            progress=False, auto_adjust=False))
        data = data.reset_index()
        if "Adj Close" in data.columns:
            data = data.drop(columns=["Adj Close"])
        data.to_csv(path, index=False, encoding="utf-8")

    data = _clean_dataframe(data)
    return data[data["Date"] <= pd.to_datetime(curr_date)]


def event_dates(symbol: str, curr_date: str) -> dict:
    """Next earnings and ex-dividend dates (Yahoo calendar), as days from the
    analysis date. Yahoo only knows upcoming dates, so for an analysis date
    more than a week in the past this returns ``{"historical": True}``.
    Unknown values are None ("unknown", never "none"). Never raises."""
    import datetime as dt
    day = pd.to_datetime(curr_date).date()
    if (dt.date.today() - day).days > 7:
        return {"historical": True}
    out = {"earnings": None, "ex_dividend": None, "days_to_earnings": None, "days_to_ex_div": None}
    try:
        cal = yf_retry(lambda: yf.Ticker(symbol).calendar) or {}
    except Exception:  # noqa: BLE001
        return out
    earn = cal.get("Earnings Date")
    if isinstance(earn, (list, tuple)):
        earn = earn[0] if earn else None
    exdiv = cal.get("Ex-Dividend Date")
    for key, val in (("earnings", earn), ("ex_dividend", exdiv)):
        try:
            d = pd.to_datetime(val).date() if val is not None else None
        except Exception:  # noqa: BLE001
            d = None
        if d is not None and d >= day:
            out[key] = d.isoformat()
            out["days_to_earnings" if key == "earnings" else "days_to_ex_div"] = (d - day).days
    return out


def get_context_markdown(symbol: str, curr_date: str, settings=None, df=None, source="") -> str:
    """Market context block (weekly trend, ADX, squeeze, HV, relative strength,
    regime, events). Each missing input is skipped, never fatal."""
    from .context_metrics import compute_context, format_context_markdown
    from .market_data import daily_bars
    symbol = str(symbol).strip().upper()
    if df is None:
        df, source = daily_bars(symbol, curr_date)
    spy = vix = None
    try:
        spy, _ = daily_bars("SPY", curr_date)
    except Exception as e:  # noqa: BLE001
        logger.warning("SPY bars unavailable: %s", e)
    try:
        vix, _ = daily_bars("$VIX", curr_date)
    except Exception as e:  # noqa: BLE001
        logger.warning("VIX bars unavailable: %s", e)
    ctx = compute_context(df, symbol, settings, spy=spy, vix=vix,
                          events=event_dates(symbol, curr_date))
    return format_context_markdown(ctx, source)


def get_swing_toolkit_markdown(symbol: str, curr_date: str, settings=None) -> str:
    """Finished markdown block, or a one-line explanation if it can't be built.
    ``settings`` (SwingSettings) defaults to the user's thinkorswim settings.
    The market-context block follows the toolkit table."""
    from .market_data import daily_bars
    symbol = str(symbol).strip().upper()
    df, source = daily_bars(symbol, curr_date)
    if df.empty:
        return f"_Swing toolkit: no daily bars for {symbol} up to {curr_date}._"
    md = format_swing_markdown(compute_swing_snapshot(df, symbol, settings))
    md += f"\n_Data: {source}._"
    try:
        md += "\n\n" + get_context_markdown(symbol, curr_date, settings, df, source)
    except Exception as e:  # noqa: BLE001
        logger.warning("market context failed for %s: %s", symbol, e)
        md += f"\n\n_Market context unavailable ({type(e).__name__})._"
    return md
