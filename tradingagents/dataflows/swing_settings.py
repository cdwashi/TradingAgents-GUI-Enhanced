"""User-tunable settings for the swing toolkit and the options trade plan.

Stored as JSON at ``$TRADINGAGENTS_GUI_HOME/swing_settings.json`` (default
``~/.tradingagents``), the app's persistent data folder, so values survive
upgrades. Edited from the GUI's Swing Toolkit tab; read fresh on every
analysis. A missing, corrupt or invalid file never breaks an analysis: it
falls back to the defaults, which are the user's thinkorswim settings.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

FILE_NAME = "swing_settings.json"
MA_TYPES = ("aema", "kama", "ema")
DATA_SOURCES = ("auto", "yahoo")
CHOICES = {
    "ma_type": [("aema", "AdaptiveEMA (thinkorswim)"), ("kama", "KAMA / MovAvgAdaptive"),
                ("ema", "EMA / ExpAverage")],
    "data_source": [("auto", "Schwab when connected, else Yahoo"), ("yahoo", "Yahoo Finance only")],
}


@dataclass(frozen=True)
class SwingSettings:
    # Data
    data_source: str = "auto"      # Schwab when connected (falls back to Yahoo), or Yahoo only
    # Trend line
    ma_type: str = "aema"          # thinkorswim AdaptiveEMA / MovAvgAdaptive (KAMA) / ExpAverage
    aema_length: int = 20
    aema_hl_length: int = 7
    kama_er_length: int = 10
    kama_fast: int = 2
    kama_slow: int = 30
    ema_length: int = 20
    slope_bars: int = 5
    flat_slope_pct: float = 0.10
    # Efficiency ratio (trend quality)
    er_length: int = 10
    er_trending: float = 0.30
    er_choppy: float = 0.15
    # Momentum / volume / volatility
    rsi_length: int = 14
    vol_avg_length: int = 50
    vol_osc_fast: int = 14
    vol_osc_slow: int = 28
    obv_lookback: int = 20
    atr_length: int = 14
    # Options trade plan
    plan_dte_min: int = 21
    plan_dte_max: int = 60
    plan_dte_target: int = 45
    min_open_interest: int = 10
    wide_spread_pct: float = 20.0      # bid/ask wider than this % of mid = thin market
    credit_width_pct: float = 2.0      # credit-spread width as % of spot
    # Context indicators (thinkorswim study defaults)
    hv_length: int = 20                # HistoricalVolatility length
    adx_length: int = 14               # ADX / DMI length, Wilder's smoothing
    squeeze_length: int = 20           # Bollinger + Keltner length
    bb_mult: float = 2.0               # BollingerBands Num_Dev
    kc_mult: float = 1.5               # KeltnerChannels factor
    weekly_slope_bars: int = 3         # weeks used for the weekly trend-line slope
    rs_short: int = 20                 # relative strength vs SPY, short window (bars)
    rs_long: int = 63                  # ... long window (about 3 months)
    regime_sma: int = 200              # SPY above/below this simple average
    # Volatility history (IV rank / percentile)
    iv_rank_days: int = 365            # look-back for IV rank, calendar days
    iv_min_history: int = 20           # days of saved IV needed before showing a rank

    # ---- derived labels, so prompts and tables always match the settings ----
    @property
    def ma_short(self) -> str:
        return {"aema": "AEMA", "kama": "KAMA", "ema": "EMA"}[self.ma_type]

    @property
    def ma_label(self) -> str:
        if self.ma_type == "aema":
            return f"AdaptiveEMA {self.aema_length}/{self.aema_hl_length}"
        if self.ma_type == "kama":
            return f"KAMA {self.kama_er_length}/{self.kama_fast}/{self.kama_slow}"
        return f"EMA {self.ema_length}"

    @property
    def min_bars(self) -> int:
        """History needed before every indicator is defined."""
        longest = max(self.vol_avg_length, self.vol_osc_slow, self.rsi_length + 1,
                      self.atr_length + 1, self.er_length + 1, self.obv_lookback,
                      self.aema_hl_length, self.kama_er_length + 1)
        return longest + self.slope_bars


DEFAULTS = SwingSettings()

# UI metadata: (key, group, label, kind, min, max, step, help)
FIELDS: list[tuple] = [
    ("data_source", "Data source", "Market data from", "choice", None, None, None,
     "Schwab gives thinkorswim's own candles and live option chains with greeks. Falls back to Yahoo when Schwab is not connected or fails."),
    ("ma_type", "Trend line", "Moving average type", "choice", None, None, None,
     "AdaptiveEMA = thinkorswim AdaptiveEMA (your chart). KAMA = MovAvgAdaptive. EMA = ExpAverage."),
    ("aema_length", "Trend line", "AdaptiveEMA length", "int", 2, 200, 1, "thinkorswim input 'length'"),
    ("aema_hl_length", "Trend line", "AdaptiveEMA hi/low length", "int", 2, 100, 1, "thinkorswim input 'highLowLength'"),
    ("kama_er_length", "Trend line", "KAMA efficiency length", "int", 2, 100, 1, "MovAvgAdaptive 'effRatioLength'"),
    ("kama_fast", "Trend line", "KAMA fast length", "int", 1, 50, 1, "MovAvgAdaptive 'fastLength'"),
    ("kama_slow", "Trend line", "KAMA slow length", "int", 2, 200, 1, "MovAvgAdaptive 'slowLength'"),
    ("ema_length", "Trend line", "EMA length", "int", 2, 400, 1, "ExpAverage 'length'"),
    ("slope_bars", "Trend line", "Slope lookback (bars)", "int", 1, 50, 1, "Bars used to measure the line's slope"),
    ("flat_slope_pct", "Trend line", "Flat if slope under (%)", "float", 0, 5, 0.01, "Slope smaller than this counts as flat"),
    ("er_length", "Trend quality", "Efficiency ratio length", "int", 2, 100, 1, "Kaufman efficiency ratio window"),
    ("er_trending", "Trend quality", "Trending at or above", "float", 0.01, 1, 0.01, "ER at/above this = trending"),
    ("er_choppy", "Trend quality", "Choppy below", "float", 0, 0.99, 0.01, "ER below this = choppy"),
    ("rsi_length", "Momentum & volume", "RSI length", "int", 2, 100, 1, "thinkorswim RSI 'length'"),
    ("vol_avg_length", "Momentum & volume", "Volume average length", "int", 2, 400, 1, "thinkorswim VolumeAvg 'length'"),
    ("vol_osc_fast", "Momentum & volume", "Volume oscillator fast", "int", 1, 200, 1, "thinkorswim VolumeOsc 'fastLength'"),
    ("vol_osc_slow", "Momentum & volume", "Volume oscillator slow", "int", 2, 400, 1, "thinkorswim VolumeOsc 'slowLength'"),
    ("obv_lookback", "Momentum & volume", "OBV / price high-low lookback", "int", 5, 200, 1, "Window for OBV trend and divergence"),
    ("atr_length", "Momentum & volume", "ATR length", "int", 2, 100, 1, "Used for stop distance"),
    ("plan_dte_min", "Options trade plan", "Expiry window from (days)", "int", 1, 365, 1, "Shortest expiry considered"),
    ("plan_dte_max", "Options trade plan", "Expiry window to (days)", "int", 2, 730, 1, "Longest expiry considered"),
    ("plan_dte_target", "Options trade plan", "Preferred days to expiry", "int", 1, 730, 1, "Pick the expiry nearest this"),
    ("min_open_interest", "Options trade plan", "Minimum open interest", "int", 0, 100000, 1, "Below this a leg is flagged thin"),
    ("wide_spread_pct", "Options trade plan", "Wide bid/ask (% of mid)", "float", 1, 200, 1, "Wider than this = thin market"),
    ("credit_width_pct", "Options trade plan", "Credit spread width (% of spot)", "float", 0.1, 20, 0.1, "Target distance between credit-spread strikes"),
    ("hv_length", "Context indicators", "Historical volatility length", "int", 5, 252, 1, "thinkorswim HistoricalVolatility 'length'"),
    ("adx_length", "Context indicators", "ADX length", "int", 2, 100, 1, "thinkorswim ADX 'length' (Wilder's)"),
    ("squeeze_length", "Context indicators", "Squeeze length", "int", 5, 100, 1, "Bollinger and Keltner 'length'"),
    ("bb_mult", "Context indicators", "Bollinger width (std devs)", "float", 0.5, 5, 0.1, "BollingerBands 'Num_Dev_Up/Dn'"),
    ("kc_mult", "Context indicators", "Keltner width (ATRs)", "float", 0.5, 5, 0.1, "KeltnerChannels 'factor'"),
    ("weekly_slope_bars", "Context indicators", "Weekly slope lookback (weeks)", "int", 1, 26, 1, "Weeks used for the weekly trend line's slope"),
    ("rs_short", "Context indicators", "Relative strength, short (bars)", "int", 5, 126, 1, "Return vs SPY over this many days"),
    ("rs_long", "Context indicators", "Relative strength, long (bars)", "int", 10, 252, 1, "Return vs SPY over this many days"),
    ("regime_sma", "Context indicators", "Market regime average (days)", "int", 20, 400, 1, "SPY above/below this simple average"),
    ("iv_rank_days", "Volatility history", "IV rank look-back (days)", "int", 30, 730, 1, "Calendar days of saved IV used for rank/percentile"),
    ("iv_min_history", "Volatility history", "Minimum IV history (days)", "int", 5, 252, 1, "Days of saved IV needed before a rank is shown"),
]
_META = {f[0]: f for f in FIELDS}
assert set(_META) == {f.name for f in fields(SwingSettings)}, "FIELDS out of sync with SwingSettings"


def validate(data: dict[str, Any] | None) -> tuple[SwingSettings, list[str]]:
    """Merge ``data`` over the defaults. Returns (settings, errors); when there
    are errors the settings returned are the defaults."""
    errors: list[str] = []
    clean: dict[str, Any] = {}
    for key, value in (data or {}).items():
        meta = _META.get(key)
        if meta is None:
            continue  # ignore unknown keys (older/newer versions)
        _, _, label, kind, lo, hi, _, _ = meta
        try:
            if kind == "choice":
                value = str(value).lower()
                if value not in {c[0] for c in CHOICES[key]}:
                    raise ValueError
            elif kind == "int":
                if isinstance(value, bool) or float(value) != int(float(value)):
                    raise ValueError
                value = int(float(value))
            else:
                value = float(value)
        except (TypeError, ValueError):
            errors.append(f"{label}: invalid value {value!r}")
            continue
        if kind != "choice" and not (lo <= value <= hi):
            errors.append(f"{label}: must be between {lo} and {hi}")
            continue
        clean[key] = value
    s = replace(DEFAULTS, **clean)
    if s.vol_osc_fast >= s.vol_osc_slow:
        errors.append("Volume oscillator: fast length must be shorter than slow length")
    if s.kama_fast >= s.kama_slow:
        errors.append("KAMA: fast length must be shorter than slow length")
    if s.er_choppy >= s.er_trending:
        errors.append("Efficiency ratio: 'choppy below' must be less than 'trending at or above'")
    if s.rs_short >= s.rs_long:
        errors.append("Relative strength: short window must be shorter than long window")
    if s.plan_dte_min >= s.plan_dte_max:
        errors.append("Expiry window: 'from' must be less than 'to'")
    elif not (s.plan_dte_min <= s.plan_dte_target <= s.plan_dte_max):
        errors.append("Preferred days to expiry must sit inside the expiry window")
    return (DEFAULTS, errors) if errors else (s, [])


def settings_path() -> Path:
    home = os.environ.get("TRADINGAGENTS_GUI_HOME")
    base = Path(home).expanduser() if home else Path.home() / ".tradingagents"
    return base / FILE_NAME


def load() -> SwingSettings:
    """Current settings. Never raises."""
    path = settings_path()
    try:
        if not path.exists():
            return DEFAULTS
        data = json.loads(path.read_text(encoding="utf-8"))
        s, errors = validate(data if isinstance(data, dict) else {})
        if errors:
            logger.warning("swing settings invalid, using defaults: %s", "; ".join(errors))
        return s
    except Exception as e:  # noqa: BLE001
        logger.warning("swing settings unreadable (%s), using defaults", e)
        return DEFAULTS


def save(data: dict[str, Any]) -> SwingSettings:
    """Validate and persist. Raises ValueError listing every problem."""
    s, errors = validate(data)
    if errors:
        raise ValueError("; ".join(errors))
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".swing_settings.", suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(asdict(s), f, indent=2)
    os.replace(tmp, path)
    return s


def reset() -> SwingSettings:
    try:
        settings_path().unlink()
    except FileNotFoundError:
        pass
    return DEFAULTS


def changed_from_defaults(s: SwingSettings) -> dict[str, Any]:
    d = asdict(DEFAULTS)
    return {k: v for k, v in asdict(s).items() if d[k] != v}
