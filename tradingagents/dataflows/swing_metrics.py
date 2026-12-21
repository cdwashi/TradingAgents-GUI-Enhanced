"""Swing-trading toolkit: AdaptiveEMA, efficiency ratio, OBV, volume, RSI.

Pure math on a daily OHLCV frame, with no I/O and no LLM. The Market Analyst
receives the finished snapshot as data, so the numbers in the report come from
here rather than from the model.

Definitions follow thinkorswim's built-in studies at their default settings,
so values line up with the user's charts:

* ``AdaptiveEMA`` (price=close, length=20, highLowLength=7): the user's
  trend line. Vitali Apirine's adaptive EMA:
  rate = 2/(length+1) * (1 + |(C - LL) - (HH - C)| / (HH - LL)) with HH/LL
  the highest high / lowest low of the last ``highLowLength`` bars, seeded
  with the first price. Matches thinkorswim exactly (AAPL 2026-12-18:
  337.36). This is what the snapshot calls "AEMA".
* ``MovAvgAdaptive`` (KAMA mode, kept as a library function, not in the table): effRatioLength=10, fastLength=2,
  slowLength=30. Seeded with the price itself for the first
  ``effRatioLength`` bars (thinkorswim's ``CompoundValue``), not with an SMA
  as stockstats does. The seed decays slowly in choppy markets, so even
  thinkorswim's value depends a little on how much history the chart loads.
  We use all available history (about 5 years).
* ``RSI``: length 14, Wilder's smoothing.
* ``VolumeAvg``: 50-bar simple average of volume, current bar included.
* ``VolumeOsc`` (fastLength=14, slowLength=28, diffType=points): 14-bar SMA
  of volume minus 28-bar SMA. thinkorswim shows it in thousands of shares
  (AAPL 2026-12-18: 1,811.182 in thinkorswim vs 1,810.875 here; the small gap
  is the data vendor's volume).
* ``OnBalanceVolume``: standard cumulative OBV. Its absolute level depends on
  the first bar loaded, so only its *trend* is reported, never its value.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

KAMA_ER_LEN, KAMA_FAST, KAMA_SLOW = 10, 2, 30
AEMA_LEN, AEMA_HL_LEN = 20, 7
RSI_LEN = 14
VOL_AVG_LEN = 50
VOL_OSC_FAST, VOL_OSC_SLOW = 14, 28
ATR_LEN = 14
SLOPE_BARS = 5        # AEMA slope measured over this many bars
OBV_LOOKBACK = 20     # 20-day highs/lows for OBV and price confirmation
FLAT_SLOPE_PCT = 0.10  # |AEMA change over SLOPE_BARS| below this % = flat

# Efficiency-ratio regime bands. Heuristic, not part of Kaufman's definition.
ER_TRENDING = 0.30
ER_CHOPPY = 0.15


# ---------------------------------------------------------------------------
# Indicator series
# ---------------------------------------------------------------------------

def efficiency_ratio(close: pd.Series, length: int = KAMA_ER_LEN) -> pd.Series:
    """Kaufman efficiency ratio: |net change| / sum of |bar-to-bar changes|.

    1.0 = perfectly straight move, 0.0 = pure noise. Zero when the window
    had no movement at all (thinkorswim behaves the same way).
    """
    close = close.astype(float)
    direction = (close - close.shift(length)).abs()
    volatility = close.diff().abs().rolling(length).sum()
    er = direction / volatility.replace(0.0, np.nan)
    er = er.where(volatility != 0, 0.0)
    return er


def kama(close: pd.Series, er_len: int = KAMA_ER_LEN, fast: int = KAMA_FAST,
         slow: int = KAMA_SLOW) -> pd.Series:
    """Kaufman's Adaptive Moving Average, thinkorswim ``MovAvgAdaptive`` style.

    sc = (ER * (2/(fast+1) - 2/(slow+1)) + 2/(slow+1)) ** 2
    KAMA[i] = KAMA[i-1] + sc[i] * (price[i] - KAMA[i-1]); the first
    ``er_len`` bars equal the price.
    """
    price = close.astype(float).to_numpy()
    n = len(price)
    out = price.copy()
    if n <= er_len:
        return pd.Series(out, index=close.index)
    er = efficiency_ratio(close, er_len).to_numpy()
    fast_sc, slow_sc = 2.0 / (fast + 1), 2.0 / (slow + 1)
    sc = (np.nan_to_num(er) * (fast_sc - slow_sc) + slow_sc) ** 2
    for i in range(er_len, n):
        out[i] = out[i - 1] + sc[i] * (price[i] - out[i - 1])
    return pd.Series(out, index=close.index)


def adaptive_ema(close: pd.Series, high: pd.Series, low: pd.Series,
                 length: int = AEMA_LEN, hl_len: int = AEMA_HL_LEN) -> pd.Series:
    """thinkorswim ``AdaptiveEMA`` (Apirine). The rate rises from the plain
    EMA rate (price mid-range) to twice it (price at the range edge)."""
    c, h, lo = close.astype(float), high.astype(float), low.astype(float)
    hh, ll = h.rolling(hl_len).max(), lo.rolling(hl_len).min()
    rng = (hh - ll).replace(0.0, np.nan)
    mult2 = (((c - ll) - (hh - c)).abs() / rng).fillna(0.0).to_numpy()
    rate = 2.0 / (length + 1) * (1.0 + mult2)
    price = c.to_numpy()
    out = price.copy()
    for i in range(1, len(price)):
        out[i] = out[i - 1] + rate[i] * (price[i] - out[i - 1])
    return pd.Series(out, index=close.index)


def wilders(values: pd.Series, length: int) -> pd.Series:
    """Wilder's smoothing: seed with the SMA of the first ``length`` values,
    then avg = prev + (x - prev) / length."""
    v = values.astype(float).to_numpy()
    out = np.full(len(v), np.nan)
    valid = np.where(~np.isnan(v))[0]
    if len(valid) < length:
        return pd.Series(out, index=values.index)
    start = valid[0]
    seed_end = start + length
    out[seed_end - 1] = np.mean(v[start:seed_end])
    for i in range(seed_end, len(v)):
        out[i] = out[i - 1] + (v[i] - out[i - 1]) / length
    return pd.Series(out, index=values.index)


def rsi(close: pd.Series, length: int = RSI_LEN) -> pd.Series:
    """Wilder RSI, the same formula as thinkorswim's ``RSI`` study."""
    chg = close.astype(float).diff()
    gain = wilders(chg.clip(lower=0), length)
    loss = wilders((-chg).clip(lower=0), length)
    rs = gain / loss.replace(0.0, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    # No losses in the window means RSI 100; a flat window means 50.
    out = out.where(loss != 0, np.where(gain > 0, 100.0, 50.0))
    return out.where(~gain.isna())


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """On-balance volume (cumulative, first bar = 0)."""
    sign = np.sign(close.astype(float).diff()).fillna(0.0)
    return (sign * volume.astype(float)).cumsum()


def atr(high: pd.Series, low: pd.Series, close: pd.Series,
        length: int = ATR_LEN) -> pd.Series:
    """Average true range with Wilder's smoothing."""
    prev = close.astype(float).shift(1)
    tr = pd.concat([(high - low), (high - prev).abs(), (low - prev).abs()],
                   axis=1).max(axis=1)
    tr.iloc[0] = high.iloc[0] - low.iloc[0]
    return wilders(tr, length)


# ---------------------------------------------------------------------------
# Snapshot
# ---------------------------------------------------------------------------

@dataclass
class SwingSnapshot:
    symbol: str
    as_of: str                    # date of the last bar used
    bars: int
    close: float
    ma: float                     # AdaptiveEMA 20/7
    ma_slope_pct: float         # % change of AEMA over SLOPE_BARS
    ma_direction: str           # rising / falling / flat
    ma_turn: str | None         # "turned up" / "turned down" within 3 bars
    price_vs_ma_pct: float
    bars_since_ma_cross: int | None
    er: float
    regime: str
    rsi: float
    rsi_regime: str
    volume: float
    vol_avg50: float
    vol_ratio: float
    vol_osc: float                # VolumeOsc 14/28 points, in shares
    vol_osc_pct: float            # same, as % of the 28-bar average
    up_day: bool
    obv_trend: str                # rising / falling / flat over OBV_LOOKBACK
    obv_at_20d_high: bool
    obv_at_20d_low: bool
    price_at_20d_high: bool
    price_at_20d_low: bool
    obv_signal: str
    atr: float
    opex: str | None
    recent: pd.DataFrame = field(repr=False, default=None)


def _direction(pct: float) -> str:
    if pct > FLAT_SLOPE_PCT:
        return "rising"
    if pct < -FLAT_SLOPE_PCT:
        return "falling"
    return "flat"


def _regime(er: float) -> str:
    if er >= ER_TRENDING:
        return "trending"
    if er < ER_CHOPPY:
        return "choppy"
    return "mixed"


def _rsi_regime(v: float) -> str:
    if v >= 70:
        return "overbought (>=70)"
    if v <= 30:
        return "oversold (<=30)"
    return "bullish (>50)" if v > 50 else "bearish (<50)" if v < 50 else "neutral (50)"


def opex_note(day: pd.Timestamp) -> str | None:
    """Monthly options expiration is the third Friday; Mar/Jun/Sep/Dec ones are
    quarterly 'quad witching'. Volume on those days is inflated mechanically."""
    day = pd.Timestamp(day)
    if day.weekday() != 4 or not 15 <= day.day <= 21:
        return None
    if day.month in (3, 6, 9, 12):
        return "quarterly options expiration (quad witching)"
    return "monthly options expiration"


def compute_swing_snapshot(df: pd.DataFrame, symbol: str) -> SwingSnapshot:
    """``df`` needs Date, High, Low, Close, Volume columns in date order, already
    cut off at the analysis date. Needs at least ~60 bars."""
    df = df.reset_index(drop=True)
    if len(df) < VOL_AVG_LEN + SLOPE_BARS:
        raise ValueError(f"need at least {VOL_AVG_LEN + SLOPE_BARS} daily bars, got {len(df)}")
    close, vol = df["Close"].astype(float), df["Volume"].astype(float)

    k = adaptive_ema(close, df["High"], df["Low"])
    er = efficiency_ratio(close)
    r = rsi(close)
    o = obv(close, vol)
    va = vol.rolling(VOL_AVG_LEN).mean()
    vslow = vol.rolling(VOL_OSC_SLOW).mean()
    vosc = vol.rolling(VOL_OSC_FAST).mean() - vslow
    a = atr(df["High"].astype(float), df["Low"].astype(float), close)

    i = len(df) - 1
    slope = (k.iloc[i] / k.iloc[i - SLOPE_BARS] - 1.0) * 100.0
    direction = _direction(slope)

    # Turn: one-bar AEMA change flipped sign in the last 3 bars.
    d1 = k.diff()
    turn = None
    for j in range(i, i - 3, -1):
        if d1.iloc[j] > 0 >= d1.iloc[j - 1]:
            turn = "turned up"
            break
        if d1.iloc[j] < 0 <= d1.iloc[j - 1]:
            turn = "turned down"
            break

    above = close > k
    since = None
    for j in range(i, 0, -1):
        if above.iloc[j] != above.iloc[j - 1]:
            since = i - j
            break

    win = slice(i - OBV_LOOKBACK + 1, i + 1)
    obv_win, px_win = o.iloc[win], close.iloc[win]
    obv_chg = o.iloc[i] - o.iloc[i - OBV_LOOKBACK + 1]
    # Normalise OBV change by average volume so "flat" means something.
    obv_norm = obv_chg / (va.iloc[i] or 1.0)
    obv_trend = "rising" if obv_norm > 1.0 else "falling" if obv_norm < -1.0 else "flat"
    obv_hi, obv_lo = o.iloc[i] >= obv_win.max(), o.iloc[i] <= obv_win.min()
    px_hi, px_lo = close.iloc[i] >= px_win.max(), close.iloc[i] <= px_win.min()

    if px_hi and not obv_hi and obv_trend != "rising":
        obv_signal = "bearish divergence: price at a 20-day high without OBV"
    elif px_lo and not obv_lo and obv_trend != "falling":
        obv_signal = "bullish divergence: price at a 20-day low without OBV"
    elif obv_hi and not px_hi:
        obv_signal = "OBV leading: OBV at a 20-day high before price"
    elif obv_lo and not px_lo:
        obv_signal = "OBV leading lower: OBV at a 20-day low before price"
    elif (direction == "rising" and obv_trend == "rising") or (
            direction == "falling" and obv_trend == "falling"):
        obv_signal = "confirming the AEMA trend"
    elif direction != "flat" and obv_trend != "flat":
        obv_signal = "diverging from the AEMA trend"
    else:
        obv_signal = "no clear signal"

    recent = pd.DataFrame({
        "Date": pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d"),
        "Close": close, "AEMA": k, "ER": er, "RSI": r,
        "Vol/Avg50": vol / va,
    }).iloc[-10:]

    return SwingSnapshot(
        symbol=symbol.upper(),
        as_of=pd.to_datetime(df["Date"].iloc[i]).strftime("%Y-%m-%d"),
        bars=len(df), close=float(close.iloc[i]), ma=float(k.iloc[i]),
        ma_slope_pct=float(slope), ma_direction=direction, ma_turn=turn,
        price_vs_ma_pct=float((close.iloc[i] / k.iloc[i] - 1.0) * 100.0),
        bars_since_ma_cross=since, er=float(er.iloc[i]), regime=_regime(float(er.iloc[i])),
        rsi=float(r.iloc[i]), rsi_regime=_rsi_regime(float(r.iloc[i])),
        volume=float(vol.iloc[i]), vol_avg50=float(va.iloc[i]),
        vol_ratio=float(vol.iloc[i] / va.iloc[i]) if va.iloc[i] else float("nan"),
        vol_osc=float(vosc.iloc[i]),
        vol_osc_pct=float(vosc.iloc[i] / vslow.iloc[i] * 100.0) if vslow.iloc[i] else float("nan"),
        up_day=bool(close.iloc[i] >= close.iloc[i - 1]),
        obv_trend=obv_trend, obv_at_20d_high=bool(obv_hi), obv_at_20d_low=bool(obv_lo),
        price_at_20d_high=bool(px_hi), price_at_20d_low=bool(px_lo),
        obv_signal=obv_signal, atr=float(a.iloc[i]),
        opex=opex_note(pd.to_datetime(df["Date"].iloc[i])), recent=recent,
    )


def format_swing_markdown(s: SwingSnapshot) -> str:
    """Markdown block. Prepended verbatim to the market report and given to the
    LLM as authoritative data."""
    side = "above" if s.price_vs_ma_pct >= 0 else "below"
    if s.bars_since_ma_cross is None:
        cross = "no cross in loaded history"
    elif s.bars_since_ma_cross == 0:
        cross = f"**crossed {side} on the last bar**"
    else:
        n = s.bars_since_ma_cross
        cross = f"crossed {side} {n} bar{'' if n == 1 else 's'} ago"
    vol_note = (f" ⚠️ {s.opex}: volume inflated mechanically, not a reliable "
                "accumulation/distribution signal" if s.opex else "")
    turn = f", **{s.ma_turn}**" if s.ma_turn else ""
    vol_day = "up day" if s.up_day else "down day"
    lines = [
        f"### Swing toolkit: {s.symbol} (daily, last bar {s.as_of})",
        "",
        "| Indicator (your thinkorswim settings) | Value | Read |",
        "|---|---|---|",
        f"| AdaptiveEMA {AEMA_LEN}/{AEMA_HL_LEN} (AEMA) | {s.ma:,.2f} | {s.ma_direction} ({s.ma_slope_pct:+.2f}% over {SLOPE_BARS} bars){turn} |",
        f"| Price vs AEMA | {s.close:,.2f} ({s.price_vs_ma_pct:+.2f}%) | {side} AEMA; {cross} |",
        f"| Efficiency ratio (10) | {s.er:.2f} | {s.regime} (trending >= {ER_TRENDING}, choppy < {ER_CHOPPY}) |",
        f"| RSI 14 (Wilder) | {s.rsi:.1f} | {s.rsi_regime} |",
        f"| Volume vs 50-day avg | {s.vol_ratio:.2f}x | {s.volume:,.0f} vs avg {s.vol_avg50:,.0f}, {vol_day}{vol_note} |",
        f"| VolumeOsc {VOL_OSC_FAST}/{VOL_OSC_SLOW} (points, thousands) | {s.vol_osc / 1000:,.3f} | "
        f"{s.vol_osc_pct:+.1f}% of the {VOL_OSC_SLOW}-day avg: short-term volume "
        f"{'expanding' if s.vol_osc > 0 else 'contracting'} |",
        f"| OBV, {OBV_LOOKBACK}-day | {s.obv_trend} | {s.obv_signal} |",
        f"| ATR 14 | {s.atr:,.2f} | AEMA is {abs(s.close - s.ma) / s.atr if s.atr else float('nan'):.1f} ATR from price |",
        "",
        "Last 10 bars:",
        "",
        "| Date | Close | AEMA | ER | RSI | Vol/Avg50 |",
        "|---|---|---|---|---|---|",
    ]
    for _, row in s.recent.iterrows():
        lines.append(
            f"| {row['Date']} | {row['Close']:,.2f} | {row['AEMA']:,.2f} | {row['ER']:.2f} "
            f"| {row['RSI']:.1f} | {row['Vol/Avg50']:.2f}x |")
    lines += ["", f"_Computed from {s.bars} daily bars (split-adjusted, not dividend-adjusted, "
                  "matching thinkorswim's default chart). OBV level depends on start date, "
                  "so only its trend is shown._"]
    return "\n".join(lines)
