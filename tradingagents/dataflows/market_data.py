"""Where market data comes from: Schwab when connected, else Yahoo Finance.

One place decides, so the swing toolkit, the context indicators, the options
plan and the thinkorswim check always agree on the source, and every report
says which one it used. Any Schwab failure falls back to Yahoo for that call
(and for the next few minutes, see ``schwab_client.COOLDOWN``).
"""

from __future__ import annotations

import datetime as dt
import logging
import os

import pandas as pd

from . import schwab_client
from .config import get_config
from .utils import safe_ticker_component

logger = logging.getLogger(__name__)

SCHWAB, YAHOO = "Schwab", "Yahoo Finance"
HISTORY_YEARS = 5


def preferred() -> str:
    """'auto' (Schwab when connected) or 'yahoo', from the Swing Toolkit settings."""
    from .swing_settings import load
    return load().data_source


def use_schwab() -> bool:
    return preferred() == "auto" and schwab_client.available()


def active_source() -> str:
    return SCHWAB if use_schwab() else YAHOO


def _schwab_cache_path(symbol: str) -> tuple[str, dt.date, dt.date]:
    safe = safe_ticker_component(symbol.replace("$", "IDX_"))
    cache_dir = get_config()["data_cache_dir"]
    os.makedirs(cache_dir, exist_ok=True)
    today = dt.date.today()
    start = today - dt.timedelta(days=365 * HISTORY_YEARS + 2)
    return os.path.join(cache_dir, f"{safe}-Schwab-daily-{start}-{today}.csv"), start, today


def _yahoo_cache_path(symbol: str) -> str:
    from .swing_yfinance import HISTORY_YEARS as YH
    safe = safe_ticker_component(symbol)
    today = pd.Timestamp.today().normalize()
    start = (today - pd.DateOffset(years=YH)).strftime("%Y-%m-%d")
    return os.path.join(get_config()["data_cache_dir"], f"{safe}-YFin-splitonly-{start}-{today:%Y-%m-%d}.csv")


def drop_today_cache(symbol: str) -> None:
    """Forget today's cached bars (both vendors), so the next fetch gets the
    final close instead of a bar cached during the session."""
    symbol = str(symbol).strip().upper()
    for make in (lambda: _schwab_cache_path(symbol)[0],
                 lambda: _yahoo_cache_path(_YAHOO_INDEX.get(symbol, symbol))):
        try:
            os.remove(make())
        except (OSError, ValueError):
            pass


def _schwab_daily(symbol: str, curr_date: str) -> pd.DataFrame:
    path, start, today = _schwab_cache_path(symbol)
    if os.path.exists(path):
        df = pd.read_csv(path, parse_dates=["Date"])
    else:
        df = schwab_client.price_history_daily(symbol, start, today)
        if df.empty:
            raise schwab_client.SchwabError(f"Schwab returned no bars for {symbol}")
        df.to_csv(path, index=False)
    return df[df["Date"] <= pd.to_datetime(curr_date)].reset_index(drop=True)


_YAHOO_INDEX = {"$VIX": "^VIX", "$SPX": "^GSPC"}


def daily_bars(symbol: str, curr_date: str) -> tuple[pd.DataFrame, str]:
    """(bars up to curr_date, source label). Split-adjusted, not
    dividend-adjusted from both vendors."""
    symbol = str(symbol).strip().upper()
    if use_schwab():
        try:
            return _schwab_daily(symbol, curr_date), SCHWAB
        except Exception as e:  # noqa: BLE001
            logger.warning("Schwab bars failed for %s, using Yahoo: %s", symbol, e)
    from . import swing_yfinance  # module attribute lookup: tests patch it
    return swing_yfinance.load_split_adjusted(_YAHOO_INDEX.get(symbol, symbol), curr_date), YAHOO
