"""Volatility context for the options plan: is premium cheap or expensive?

Pure math, no I/O. Inputs are numbers already computed elsewhere (ATM IV per
expiration from ``options_metrics``, HV and ATR from daily bars) plus the
saved IV history rows (``iv_history/<SYM>.csv``).

* IV30: a constant-maturity 30-day ATM IV, interpolated in total variance
  (IV^2 x days) between the expirations either side of 30 days. Comparing IV
  across days needs a fixed maturity: raw front-month IV drifts as expiry
  nears.
* IV rank = (today - low) / (high - low) of IV30 over the look-back; IV
  percentile = share of days with IV30 below today. Shown only once enough
  days are saved; before that the block says how many days it has. History
  is kept per data source and never mixed (Schwab and Yahoo IVs differ).
* Term structure: front (~2-4 weeks) vs back (~2-3 months) ATM IV. Front well
  above back (backwardation) means the market is pricing a near-term event.
* IV vs HV: implied vs realised volatility. Above 1 = options price in more
  movement than the stock has had; below 1 = cheap relative to recent moves.
* Implied daily move (spot x IV / sqrt(252)) vs ATR: the same comparison in
  dollars per day.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field

TARGET_DAYS = 30


def iv_at(points: list[tuple[int, float]], days: int = TARGET_DAYS) -> float | None:
    """Constant-maturity IV from (dte, iv) points, variance-time interpolation.
    Uses the nearest single point only if it is within 2 weeks of ``days``."""
    pts = sorted((int(d), float(v)) for d, v in points
                 if d is not None and v is not None and v > 0 and int(d) > 0)
    if not pts:
        return None
    below = [p for p in pts if p[0] <= days]
    above = [p for p in pts if p[0] >= days]
    if below and above:
        (d1, v1), (d2, v2) = below[-1], above[0]
        if d1 == d2:
            return v1
        w1, w2 = v1 * v1 * d1, v2 * v2 * d2
        var = w1 + (w2 - w1) * (days - d1) / (d2 - d1)
        return math.sqrt(var / days) if var > 0 else None
    near = min(pts, key=lambda p: abs(p[0] - days))
    return near[1] if abs(near[0] - days) <= 14 else None


def iv30_series(rows: list[dict], source: str) -> dict[str, float]:
    """date -> IV30 from saved history rows of one data source. Rows written
    before the source column existed came from Yahoo."""
    by_day: dict[str, list[tuple[int, float]]] = {}
    for r in rows:
        if (r.get("source") or "Yahoo Finance") != source:
            continue
        try:
            by_day.setdefault(r["date"], []).append((int(float(r["dte"])), float(r["atm_iv"])))
        except (KeyError, TypeError, ValueError):
            continue
    out = {}
    for day, pts in by_day.items():
        v = iv_at(pts)
        if v is not None:
            out[day] = v
    return out


def iv_rank(series: dict[str, float], today: str, current: float, look_back_days: int,
            min_days: int) -> dict:
    """{'rank', 'percentile', 'low', 'high', 'days'}; rank/percentile are None
    until ``min_days`` days of history exist."""
    t = dt.date.fromisoformat(today)
    start = t - dt.timedelta(days=look_back_days)
    vals = [v for d, v in series.items() if start <= dt.date.fromisoformat(d) <= t]
    out = {"days": len(vals), "rank": None, "percentile": None, "low": None, "high": None}
    if len(vals) < min_days:
        return out
    lo, hi = min(vals), max(vals)
    out.update(low=lo, high=hi,
               rank=(current - lo) / (hi - lo) * 100.0 if hi > lo else 50.0,
               percentile=sum(v < current for v in vals) / len(vals) * 100.0)
    return out


@dataclass
class VolContext:
    iv30: float | None = None
    plan_iv: float | None = None          # ATM IV at the plan's expiry
    hv: float | None = None               # decimal, e.g. 0.28
    atr: float | None = None
    spot: float | None = None
    front: tuple | None = None            # (dte, iv)
    back: tuple | None = None
    rank: dict = field(default_factory=dict)
    events: dict = field(default_factory=dict)
    source: str = ""
    hv_length: int = 20
    atr_length: int = 14
    min_days: int = 20


def build(metrics_points: list[tuple[int, float]], plan_iv: float | None, hv_pct: float | None,
          atr: float | None, spot: float, history_rows: list[dict], today: str, source: str,
          look_back_days: int, min_days: int, events: dict | None = None,
          hv_length: int = 20, atr_length: int = 14) -> VolContext:
    pts = sorted((d, v) for d, v in metrics_points if v)
    vc = VolContext(plan_iv=plan_iv, hv=None if hv_pct is None else hv_pct / 100.0, atr=atr,
                    spot=spot, events=dict(events or {}), source=source,
                    hv_length=hv_length, atr_length=atr_length, min_days=min_days)
    vc.iv30 = iv_at(pts)
    front = [p for p in pts if 7 <= p[0] <= 35]
    back = [p for p in pts if 50 <= p[0] <= 120]
    if front and back:
        vc.front, vc.back = front[0], back[-1]
    series = iv30_series(history_rows, source)
    if vc.iv30 is not None:
        series[today] = vc.iv30
        vc.rank = iv_rank(series, today, vc.iv30, look_back_days, min_days)
    return vc


def _p(v) -> str:
    return "n/a" if v is None else f"{v * 100:.1f}%"


VOL_HEADER = "### Volatility context:"


def format_markdown(vc: VolContext, symbol: str) -> str:
    lines = [f"{VOL_HEADER} {symbol}", "", "| Measure | Value | Read |", "|---|---|---|"]
    r = vc.rank
    if vc.iv30 is not None:
        if r.get("rank") is not None:
            lean = ("high: favours selling premium (covered calls, credit spreads)" if r["rank"] >= 60
                    else "low: favours buying premium (long options, debit spreads)" if r["rank"] <= 30
                    else "middle of its range")
            lines.append(f"| IV rank / percentile (30-day IV) | {r['rank']:.0f} / {r['percentile']:.0f} | "
                         f"IV30 {_p(vc.iv30)}, range {_p(r['low'])}-{_p(r['high'])} over {r['days']} saved days; {lean} |")
        else:
            lines.append(f"| IV rank / percentile | building history | IV30 {_p(vc.iv30)}; "
                         f"{r.get('days', 0)} of {vc.min_days} days saved so far (grows each day this ticker "
                         "is analysed or on the watchlist). Use IV vs HV meanwhile. |")
    if vc.plan_iv is not None and vc.hv:
        ratio = vc.plan_iv / vc.hv
        read = ("options pricey vs realised moves" if ratio >= 1.25 else
                "options cheap vs realised moves" if ratio <= 0.9 else "roughly in line")
        lines.append(f"| IV vs HV{vc.hv_length} | {ratio:.2f}x | plan-expiry IV {_p(vc.plan_iv)} vs "
                     f"historical {_p(vc.hv)}: {read} |")
    if vc.plan_iv is not None and vc.atr and vc.spot:
        daily = vc.spot * vc.plan_iv / math.sqrt(252)
        lines.append(f"| Implied daily move vs ATR{vc.atr_length} | {daily / vc.atr:.2f}x | "
                     f"±{daily:,.2f}/day implied vs ATR {vc.atr:,.2f} |")
    if vc.front and vc.back:
        ratio = vc.front[1] / vc.back[1]
        read = ("backwardation: near-term event priced in" if ratio >= 1.05 else
                "contango: normal" if ratio <= 0.97 else "flat")
        de = (vc.events or {}).get("days_to_earnings")
        if de is not None and vc.front[0] < de <= vc.back[0]:
            read += f"; earnings in {de}d fall between the two expiries, lifting the later one's IV"
        elif de is not None and de <= vc.front[0]:
            read += f"; earnings in {de}d fall before both expiries"
        lines.append(f"| Term structure | {ratio:.2f}x | {vc.front[0]}d IV {_p(vc.front[1])} vs "
                     f"{vc.back[0]}d IV {_p(vc.back[1])}: {read} |")
    ev = vc.events
    if ev and not ev.get("historical"):
        de, dd = ev.get("days_to_earnings"), ev.get("days_to_ex_div")
        lines.append(f"| Next earnings / ex-dividend | {'unknown' if de is None else f'{de}d'} / "
                     f"{'unknown' if dd is None else f'{dd}d'} | {ev.get('earnings') or 'earnings date not published'}; "
                     f"{ev.get('ex_dividend') or 'no ex-dividend date announced'} |")
    lines += ["", f"_Volatility data: {vc.source}._"]
    return "\n".join(lines)
