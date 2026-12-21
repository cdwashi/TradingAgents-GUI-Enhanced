"""yfinance data for the swing toolkit.

Uses its own cache of *split-adjusted but not dividend-adjusted* daily bars
(``auto_adjust=False`` -> the ``Close`` column). thinkorswim charts default to
that basis, while the shared ``load_ohlcv`` cache is dividend-adjusted, so the
shared loader is deliberately left alone.
"""

from __future__ import annotations

import os

import pandas as pd
import yfinance as yf

from .config import get_config
from .stockstats_utils import _clean_dataframe, yf_retry
from .swing_metrics import compute_swing_snapshot, format_swing_markdown
from .utils import safe_ticker_component

HISTORY_YEARS = 5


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


def get_swing_toolkit_markdown(symbol: str, curr_date: str, settings=None) -> str:
    """Finished markdown block, or a one-line explanation if it can't be built.
    ``settings`` (SwingSettings) defaults to the user's thinkorswim settings."""
    symbol = str(symbol).strip().upper()
    df = load_split_adjusted(symbol, curr_date)
    if df.empty:
        return f"_Swing toolkit: no daily bars for {symbol} up to {curr_date}._"
    return format_swing_markdown(compute_swing_snapshot(df, symbol, settings))
