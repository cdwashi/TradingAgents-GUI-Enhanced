"""Context indicators around the swing toolkit: the bigger picture.

Pure math on daily OHLCV frames (no I/O, no LLM), like ``swing_metrics``.
Definitions follow thinkorswim's built-in studies at their default inputs,
with lengths from ``SwingSettings``:

* ``HistoricalVolatility`` (length 20): population standard deviation of
  daily log returns x sqrt(252), as a percentage.
* ``ADX`` / ``DMI`` (length 14, Wilder's smoothing): +DI/-DI from directional
  movement over the true range, DX = 100*|+DI - -DI|/(+DI + -DI), ADX = the
  Wilder average of DX.
* Squeeze: ``BollingerBands`` (20, 2 standard deviations, population) inside
  ``KeltnerChannels`` (20 SMA, 1.5 x the 20-bar simple average true range).
  "On" while the Bollinger bands sit inside the Keltner channel; "fired" when
  a squeeze ended within the last 3 bars. Volatility compresses before it
  expands, so a squeeze often precedes a large move (direction not implied).
* Weekly trend: the same trend line as the daily toolkit, on weekly bars
  (weeks ending Friday; the current week is partial until Friday's close).
* Relative strength: the stock's return minus SPY's over the short/long
  windows, plus whether the stock/SPY ratio is above its 20-day average.
* Market regime: SPY vs its 200-day simple average, and the VIX level.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .swing_metrics import atr as _atr_wilder, trend_line, wilders
from .swing_settings import DEFAULTS as _D, SwingSettings

TRADING_DAYS = 252


# ---------------------------------------------------------------------------
# Series
# ---------------------------------------------------------------------------

def hist_vol(close: pd.Series, length: int = 20) -> pd.Series:
    """Annualised historical volatility in percent (thinkorswim
    HistoricalVolatility: StDev(log returns, length) * sqrt(252))."""
    lr = np.log(close.astype(float) / close.astype(float).shift(1))
    return lr.rolling(length).std(ddof=0) * math.sqrt(TRADING_DAYS) * 100.0


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev = close.astype(float).shift(1)
    tr = pd.concat([(high - low), (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    tr.iloc[0] = high.iloc[0] - low.iloc[0]
    return tr


def dmi_adx(high: pd.Series, low: pd.Series, close: pd.Series,
            length: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    """(+DI, -DI, ADX), thinkorswim DMI/ADX with Wilder's averaging."""
    h, lo, c = high.astype(float), low.astype(float), close.astype(float)
    up, down = h.diff(), -lo.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=h.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=h.index)
    plus_dm.iloc[0] = minus_dm.iloc[0] = np.nan
    tr = true_range(h, lo, c)
    tr.iloc[0] = np.nan
    atr_w = wilders(tr, length)
    plus_di = 100.0 * wilders(plus_dm, length) / atr_w
    minus_di = 100.0 * wilders(minus_dm, length) / atr_w
    tot = plus_di + minus_di
    dx = (100.0 * (plus_di - minus_di).abs() / tot.replace(0.0, np.nan)).where(tot != 0, 0.0)
    dx = dx.where(~tot.isna())
    return plus_di, minus_di, wilders(dx, length)


def squeeze_series(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 20,
                   bb_mult: float = 2.0, kc_mult: float = 1.5) -> pd.DataFrame:
    c = close.astype(float)
    mid = c.rolling(length).mean()
    sd = c.rolling(length).std(ddof=0)
    kc_atr = true_range(high.astype(float), low.astype(float), c).rolling(length).mean()
    out = pd.DataFrame({
        "mid": mid, "bb_up": mid + bb_mult * sd, "bb_dn": mid - bb_mult * sd,
        "kc_up": mid + kc_mult * kc_atr, "kc_dn": mid - kc_mult * kc_atr})
    out["on"] = (out["bb_up"] < out["kc_up"]) & (out["bb_dn"] > out["kc_dn"])
    out.loc[mid.isna() | kc_atr.isna(), "on"] = False
    out["bb_width_pct"] = (out["bb_up"] - out["bb_dn"]) / mid * 100.0
    return out


def to_weekly(df: pd.DataFrame) -> pd.DataFrame:
    """Daily -> weekly bars (weeks ending Friday), like thinkorswim's W chart."""
    d = df.copy()
    d["Date"] = pd.to_datetime(d["Date"])
    how = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    w = d.set_index("Date").resample("W-FRI").agg({k: v for k, v in how.items() if k in d.columns})
    return w.dropna(subset=["Close"]).reset_index()


# ---------------------------------------------------------------------------
# Snapshot
# ---------------------------------------------------------------------------

@dataclass
class ContextSnapshot:
    symbol: str
    as_of: str
    hv: float | None = None
    hv_1y_low: float | None = None
    hv_1y_high: float | None = None
    atr_pct: float | None = None
    adx: float | None = None
    plus_di: float | None = None
    minus_di: float | None = None
    adx_rising: bool | None = None
    squeeze_on: bool | None = None
    squeeze_bars: int = 0
    squeeze_fired_ago: int | None = None
    squeeze_bias: str = ""
    bb_width_pct: float | None = None
    weekly: dict = field(default_factory=dict)
    rs: dict = field(default_factory=dict)
    regime: dict = field(default_factory=dict)
    events: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    settings: SwingSettings = field(repr=False, default=_D)


def _f(v) -> float | None:
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def _pct_change(s: pd.Series, n: int) -> float | None:
    if len(s) <= n:
        return None
    return (float(s.iloc[-1]) / float(s.iloc[-1 - n]) - 1.0) * 100.0


def compute_context(df: pd.DataFrame, symbol: str, settings: SwingSettings | None = None,
                    spy: pd.DataFrame | None = None, vix: pd.DataFrame | None = None,
                    events: dict | None = None) -> ContextSnapshot:
    """``df``/``spy``/``vix``: Date, High, Low, Close (Volume for df), cut off at
    the analysis date. Missing pieces become None with a note; never raises
    for short history."""
    st = settings or _D
    df = df.reset_index(drop=True)
    c, h, lo = df["Close"].astype(float), df["High"].astype(float), df["Low"].astype(float)
    snap = ContextSnapshot(symbol=symbol.upper(),
                           as_of=pd.to_datetime(df["Date"].iloc[-1]).strftime("%Y-%m-%d"),
                           settings=st, events=dict(events or {}))

    hv = hist_vol(c, st.hv_length)
    snap.hv = _f(hv.iloc[-1])
    last_year = hv.iloc[-TRADING_DAYS:].dropna()
    if len(last_year) >= 60:
        snap.hv_1y_low, snap.hv_1y_high = float(last_year.min()), float(last_year.max())
    a = _atr_wilder(h, lo, c, st.atr_length)
    snap.atr_pct = _f(a.iloc[-1] / c.iloc[-1] * 100.0)

    pdi, mdi, adx = dmi_adx(h, lo, c, st.adx_length)
    snap.adx, snap.plus_di, snap.minus_di = _f(adx.iloc[-1]), _f(pdi.iloc[-1]), _f(mdi.iloc[-1])
    if len(adx.dropna()) > 5:
        snap.adx_rising = bool(adx.iloc[-1] > adx.iloc[-6])

    sq = squeeze_series(h, lo, c, st.squeeze_length, st.bb_mult, st.kc_mult)
    on = sq["on"].to_numpy()
    if not sq["mid"].isna().iloc[-1]:
        snap.squeeze_on = bool(on[-1])
        snap.bb_width_pct = _f(sq["bb_width_pct"].iloc[-1])
        n = 0
        while n < len(on) and on[-1 - n]:
            n += 1
        snap.squeeze_bars = n
        if not on[-1]:
            for k in range(1, 4):
                if len(on) > k and on[-1 - k]:
                    snap.squeeze_fired_ago = k - 1
                    break
        mid_slope = sq["mid"].iloc[-1] - sq["mid"].iloc[-4] if len(sq) > 4 else 0
        above = c.iloc[-1] > sq["mid"].iloc[-1]
        snap.squeeze_bias = ("up" if above and mid_slope > 0 else
                             "down" if not above and mid_slope < 0 else "unclear")

    wk = to_weekly(df)
    need = max(st.weekly_slope_bars + 2, (st.aema_hl_length if st.ma_type == "aema" else 0) + 2, 10)
    if len(wk) >= need:
        line = trend_line(wk, st)
        sl = (line.iloc[-1] / line.iloc[-1 - st.weekly_slope_bars] - 1.0) * 100.0
        flat = st.flat_slope_pct * 2
        direction = "rising" if sl > flat else "falling" if sl < -flat else "flat"
        last_day = pd.to_datetime(df["Date"].iloc[-1])
        snap.weekly = {"ma": float(line.iloc[-1]), "slope_pct": float(sl), "direction": direction,
                       "close_vs_ma_pct": float((wk["Close"].iloc[-1] / line.iloc[-1] - 1) * 100),
                       "partial": last_day.weekday() != 4, "weeks": len(wk)}
    else:
        snap.notes.append("weekly trend: not enough history")

    if spy is not None and not spy.empty:
        m = pd.merge(df[["Date", "Close"]].assign(Date=pd.to_datetime(df["Date"])),
                     spy[["Date", "Close"]].assign(Date=pd.to_datetime(spy["Date"])),
                     on="Date", suffixes=("", "_spy"))
        if len(m) > st.rs_long:
            rs_line = m["Close"] / m["Close_spy"]
            rs_ma = rs_line.rolling(20).mean()
            short = (_pct_change(m["Close"], st.rs_short), _pct_change(m["Close_spy"], st.rs_short))
            long_ = (_pct_change(m["Close"], st.rs_long), _pct_change(m["Close_spy"], st.rs_long))
            snap.rs = {"short": short, "long": long_,
                       "short_diff": short[0] - short[1], "long_diff": long_[0] - long_[1],
                       "rs_above_ma": bool(rs_line.iloc[-1] > rs_ma.iloc[-1])}
        else:
            snap.notes.append("relative strength: not enough overlapping history with SPY")
        sc = spy["Close"].astype(float)
        if len(sc) >= st.regime_sma:
            sma = sc.rolling(st.regime_sma).mean().iloc[-1]
            snap.regime["spy_vs_sma_pct"] = float((sc.iloc[-1] / sma - 1) * 100)
            snap.regime["spy_above"] = bool(sc.iloc[-1] > sma)
    if vix is not None and not vix.empty:
        v = float(vix["Close"].iloc[-1])
        snap.regime["vix"] = v
        snap.regime["vix_read"] = ("calm (<15)" if v < 15 else "normal (15-20)" if v < 20
                                   else "elevated (20-30)" if v < 30 else "stressed (30+)")
    return snap


def _n(v, fmt="{:,.2f}") -> str:
    return "n/a" if v is None else fmt.format(v)


def _days(d) -> str:
    return "unknown" if d is None else ("today" if d == 0 else f"{d} days")


def format_context_markdown(s: ContextSnapshot, source: str = "") -> str:
    st, m = s.settings, s.settings.ma_short
    rows = ["### Market context: " + f"{s.symbol} (daily, last bar {s.as_of})", "",
            "| Indicator | Value | Read |", "|---|---|---|"]
    if s.weekly:
        w = s.weekly
        rows.append(f"| Weekly {st.ma_label} | {w['ma']:,.2f} | {w['direction']} "
                    f"({w['slope_pct']:+.2f}% over {st.weekly_slope_bars} weeks); weekly close "
                    f"{w['close_vs_ma_pct']:+.2f}% vs the line"
                    f"{' (current week partial)' if w['partial'] else ''} |")
    if s.adx is not None:
        strength = ("strong trend (>=25)" if s.adx >= 25 else "weak/no trend (<20)" if s.adx < 20
                    else "developing (20-25)")
        lead = "+DI leads (buyers)" if (s.plus_di or 0) > (s.minus_di or 0) else "-DI leads (sellers)"
        rows.append(f"| ADX {st.adx_length} | {s.adx:.1f} | {strength}, "
                    f"{'rising' if s.adx_rising else 'falling'}; +DI {_n(s.plus_di, '{:.1f}')} / "
                    f"-DI {_n(s.minus_di, '{:.1f}')}, {lead} |")
    if s.squeeze_on is not None:
        if s.squeeze_on:
            sq = f"ON for {s.squeeze_bars} bar{'s' if s.squeeze_bars != 1 else ''}: volatility compressed, a larger move often follows"
        elif s.squeeze_fired_ago is not None:
            sq = (f"FIRED {'on the last bar' if s.squeeze_fired_ago == 0 else f'{s.squeeze_fired_ago} bar(s) ago'}"
                  f", bias {s.squeeze_bias}")
        else:
            sq = "off"
        rows.append(f"| Squeeze (BB {st.squeeze_length}/{st.bb_mult:g} in KC {st.kc_mult:g}) | "
                    f"{'on' if s.squeeze_on else 'off'} | {sq}; Bollinger width {_n(s.bb_width_pct, '{:.1f}')}% of price |")
    if s.hv is not None:
        rng = (f"; 1-year range {s.hv_1y_low:.1f}%-{s.hv_1y_high:.1f}%"
               if s.hv_1y_low is not None else "")
        rows.append(f"| Historical volatility {st.hv_length} | {s.hv:.1f}% | annualised{rng}; "
                    f"ATR {st.atr_length} = {_n(s.atr_pct, '{:.2f}')}% of price per day |")
    if s.rs:
        r = s.rs
        lead = lambda d: "outperforming" if d > 0 else "underperforming"  # noqa: E731
        rows.append(f"| Relative strength vs SPY | {r['short_diff']:+.1f} / {r['long_diff']:+.1f} pts | "
                    f"{st.rs_short}d: {r['short'][0]:+.1f}% vs SPY {r['short'][1]:+.1f}% ({lead(r['short_diff'])}); "
                    f"{st.rs_long}d: {r['long'][0]:+.1f}% vs {r['long'][1]:+.1f}% ({lead(r['long_diff'])}); "
                    f"ratio {'above' if r['rs_above_ma'] else 'below'} its 20-day average |")
    if s.regime:
        g = s.regime
        parts = []
        if "spy_vs_sma_pct" in g:
            parts.append(f"SPY {g['spy_vs_sma_pct']:+.1f}% vs its {st.regime_sma}-day average "
                         f"({'risk-on' if g['spy_above'] else 'risk-off'})")
        if "vix" in g:
            parts.append(f"VIX {g['vix']:.1f}, {g['vix_read']}")
        rows.append(f"| Market regime | {'above' if g.get('spy_above') else 'below' if 'spy_above' in g else 'n/a'} | {'; '.join(parts)} |")
    ev = s.events
    if ev:
        if ev.get("historical"):
            rows.append("| Earnings / ex-dividend | n/a | event dates are only known for upcoming dates; this analysis date is in the past |")
        else:
            warn = ""
            de = ev.get("days_to_earnings")
            if de is not None and de <= st.plan_dte_max:
                warn = f" ⚠️ inside your {st.plan_dte_min}-{st.plan_dte_max} day option window"
            rows.append(f"| Next earnings | {_days(de)} | {ev.get('earnings') or 'date not published'}{warn} |")
            dd = ev.get("days_to_ex_div")
            rows.append(f"| Next ex-dividend | {_days(dd)} | {ev.get('ex_dividend') or 'none announced or not paying'} |")
    rows.append("")
    note = "_Context indicators use thinkorswim's default study inputs (editable in the Swing Toolkit tab)."
    if source:
        note += f" Data: {source}."
    rows.append(note + "_")
    if s.notes:
        rows.append("_Not shown: " + "; ".join(s.notes) + "._")
    return "\n".join(rows)
