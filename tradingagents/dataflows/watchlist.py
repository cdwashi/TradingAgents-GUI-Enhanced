"""Watchlist and its nightly scan.

After each weekday's close the app (``gui/swing_routes.py`` starts the
thread) runs every watchlist ticker once:
  * saves today's option IV, which is what IV rank needs to build history;
  * computes the swing toolkit and market context, and flags alerts
    (trend-line cross or turn, RSI extremes, a squeeze firing, IV rank
    extremes, earnings coming up).
Results go to ``watchlist_scan.json`` and show in the Swing Toolkit tab.
Nothing is sent anywhere: no email, no orders.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")
LIST_FILE, SCAN_FILE = "watchlist.json", "watchlist_scan.json"
MAX_TICKERS = 40
DEFAULT = {"tickers": [], "enabled": True, "run_time_et": "16:30"}
_TICKER = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")
_run_lock = threading.Lock()
_progress = {"running": False, "done": 0, "total": 0, "current": ""}


def _home() -> Path:
    h = os.environ.get("TRADINGAGENTS_GUI_HOME")
    return Path(h).expanduser() if h else Path.home() / ".tradingagents"


def _read(name: str, default):
    try:
        return json.loads((_home() / name).read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return default


def _write(name: str, data) -> None:
    p = _home() / name
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=f".{name}.", suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    os.replace(tmp, p)


def load() -> dict:
    d = {**DEFAULT, **(_read(LIST_FILE, {}) or {})}
    d["tickers"] = [t for t in d.get("tickers") or [] if isinstance(t, str)]
    return d


def save(tickers, enabled: bool = True, run_time_et: str = "16:30") -> dict:
    """Validate and store. Raises ValueError listing the problems."""
    if isinstance(tickers, str):
        tickers = re.split(r"[\s,;]+", tickers)
    clean, bad = [], []
    for t in tickers or []:
        t = str(t).strip().upper()
        if not t:
            continue
        (clean if _TICKER.match(t) else bad).append(t)
    clean = list(dict.fromkeys(clean))
    errors = []
    if bad:
        errors.append(f"Not valid tickers: {', '.join(bad[:10])}")
    if len(clean) > MAX_TICKERS:
        errors.append(f"At most {MAX_TICKERS} tickers")
    if not re.match(r"^([01]\d|2[0-3]):[0-5]\d$", str(run_time_et)):
        errors.append("Run time must be HH:MM (24-hour, New York time)")
    if errors:
        raise ValueError("; ".join(errors))
    d = {"tickers": clean, "enabled": bool(enabled), "run_time_et": run_time_et}
    _write(LIST_FILE, d)
    return d


def last_scan() -> dict:
    return _read(SCAN_FILE, {}) or {}


def progress() -> dict:
    return dict(_progress)


def _alerts(snap, ctx, iv: dict) -> list[str]:
    st = snap.settings
    out = []
    if snap.bars_since_ma_cross == 0:
        out.append(f"crossed {'above' if snap.price_vs_ma_pct >= 0 else 'below'} {st.ma_short}")
    if snap.ma_turn:
        out.append(f"{st.ma_short} {snap.ma_turn}")
    if snap.rsi >= 70:
        out.append(f"RSI {snap.rsi:.0f} overbought")
    elif snap.rsi <= 30:
        out.append(f"RSI {snap.rsi:.0f} oversold")
    if ctx.squeeze_fired_ago is not None and ctx.squeeze_fired_ago <= 1:
        out.append(f"squeeze fired ({ctx.squeeze_bias})")
    r = iv.get("rank")
    if r is not None and r >= 80:
        out.append(f"IV rank {r:.0f}: premium rich")
    elif r is not None and r <= 20:
        out.append(f"IV rank {r:.0f}: premium cheap")
    de = (ctx.events or {}).get("days_to_earnings")
    if de is not None and de <= 14:
        out.append(f"earnings in {de} days")
    return out


def scan_one(ticker: str, today: str, spy=None, vix=None) -> dict:
    from .context_metrics import compute_context
    from .market_data import daily_bars
    from .options_yfinance import record_iv
    from .swing_metrics import compute_swing_snapshot
    from .swing_settings import load as load_settings
    from .swing_yfinance import event_dates
    st = load_settings()
    row: dict = {"ticker": ticker}
    try:
        iv = record_iv(ticker)
    except Exception as e:  # noqa: BLE001
        iv = {}
        row["iv_error"] = str(e)
    df, source = daily_bars(ticker, today)
    snap = compute_swing_snapshot(df, ticker, st)
    ctx = compute_context(df, ticker, st, spy=spy, vix=vix, events=event_dates(ticker, today))
    row.update({
        "as_of": snap.as_of, "close": round(snap.close, 2), "source": source,
        "ma": round(snap.ma, 2), "ma_dir": snap.ma_direction,
        "vs_ma_pct": round(snap.price_vs_ma_pct, 2), "rsi": round(snap.rsi, 1),
        "adx": None if ctx.adx is None else round(ctx.adx, 1),
        "squeeze": ("on" if ctx.squeeze_on else
                    "fired" if ctx.squeeze_fired_ago is not None else "off"),
        "weekly": (ctx.weekly or {}).get("direction"),
        "rs_long": None if not ctx.rs else round(ctx.rs["long_diff"], 1),
        "iv30": None if iv.get("iv30") is None else round(iv["iv30"] * 100, 1),
        "iv_rank": None if iv.get("rank") is None else round(iv["rank"]),
        "iv_days": iv.get("days", 0),
        "earnings_days": (ctx.events or {}).get("days_to_earnings"),
        "alerts": _alerts(snap, ctx, iv),
    })
    return row


def run_scan(tickers: list[str] | None = None) -> dict:
    """Scan now. Returns the saved result; a second concurrent call is refused."""
    if not _run_lock.acquire(blocking=False):
        raise RuntimeError("A watchlist scan is already running")
    try:
        from .market_data import active_source, daily_bars
        tickers = tickers if tickers is not None else load()["tickers"]
        today = dt.datetime.now(ET).strftime("%Y-%m-%d")
        _progress.update(running=True, done=0, total=len(tickers), current="")
        from .market_data import drop_today_cache
        for sym in ["SPY", "$VIX", *tickers]:
            drop_today_cache(sym)          # use the final close, not an intraday bar
        spy = vix = None
        try:
            spy, _ = daily_bars("SPY", today)
            vix, _ = daily_bars("$VIX", today)
        except Exception as e:  # noqa: BLE001
            logger.warning("watchlist: SPY/VIX unavailable: %s", e)
        rows, errors = [], []
        for t in tickers:
            _progress["current"] = t
            try:
                rows.append(scan_one(t, today, spy, vix))
            except Exception as e:  # noqa: BLE001
                errors.append(f"{t}: {type(e).__name__}: {e}")
            _progress["done"] += 1
            time.sleep(0.5)  # stay far below Schwab's request limit
        result = {"ran_at": dt.datetime.now(ET).isoformat(timespec="minutes"),
                  "date": today, "source": active_source(), "rows": rows, "errors": errors}
        _write(SCAN_FILE, result)
        return result
    finally:
        _progress.update(running=False, current="")
        _run_lock.release()


def _due(now: dt.datetime, cfg: dict, last: dict) -> bool:
    if not cfg.get("enabled") or not cfg.get("tickers") or now.weekday() >= 5:
        return False
    hh, mm = (int(x) for x in cfg.get("run_time_et", "16:30").split(":"))
    if (now.hour, now.minute) < (hh, mm):
        return False
    return last.get("date") != now.strftime("%Y-%m-%d")


_started = False


def start_scheduler(interval: int = 600) -> None:
    """Background thread: checks every 10 minutes whether today's scan is due."""
    global _started
    if _started:
        return
    _started = True

    def loop():
        while True:
            try:
                if _due(dt.datetime.now(ET), load(), last_scan()):
                    logger.info("watchlist: nightly scan starting")
                    run_scan()
            except Exception as e:  # noqa: BLE001
                logger.warning("watchlist scheduler: %s", e)
            time.sleep(interval)

    threading.Thread(target=loop, name="watchlist-scheduler", daemon=True).start()
