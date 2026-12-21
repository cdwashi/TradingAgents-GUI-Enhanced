"""API for the Swing Toolkit tab: view, change and reset the indicator and
options-plan settings, and check computed values against thinkorswim.

Kept in its own module (registered with one line in ``app.py``) so upstream
syncs of ``app.py`` stay conflict-free.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import asdict

from flask import Blueprint, jsonify, request

from tradingagents.dataflows import swing_settings as ss

bp = Blueprint("swing", __name__)

# How close a thinkorswim reading must be to count as a match. Prices and RSI
# are compared at thinkorswim's display precision; volume differs a little
# between data vendors, so it gets a relative tolerance.
TOLERANCE = {"ma": 0.011, "rsi": 0.051, "vol_osc_pct": 0.5}


def _payload(s: ss.SwingSettings) -> dict:
    return {
        "values": asdict(s),
        "defaults": asdict(ss.DEFAULTS),
        "changed": ss.changed_from_defaults(s),
        "labels": {"ma": s.ma_label, "ma_short": s.ma_short},
        "fields": [
            {"key": k, "group": g, "label": label, "kind": kind, "min": lo, "max": hi,
             "step": step, "help": hlp,
             **({"choices": [["aema", "AdaptiveEMA (thinkorswim)"],
                             ["kama", "KAMA / MovAvgAdaptive"],
                             ["ema", "EMA / ExpAverage"]]} if kind == "choice" else {})}
            for k, g, label, kind, lo, hi, step, hlp in ss.FIELDS
        ],
        "path": str(ss.settings_path()),
    }


@bp.route("/api/swing/settings", methods=["GET"])
def get_settings():
    return jsonify(_payload(ss.load()))


@bp.route("/api/swing/settings", methods=["POST"])
def save_settings():
    body = request.get_json(silent=True) or {}
    try:
        s = ss.save(body.get("values") or {})
    except ValueError as e:
        return jsonify({"ok": False, "errors": str(e).split("; ")}), 400
    _clear_toolkit_cache()
    return jsonify({"ok": True, **_payload(s)})


@bp.route("/api/swing/settings/reset", methods=["POST"])
def reset_settings():
    s = ss.reset()
    _clear_toolkit_cache()
    return jsonify({"ok": True, **_payload(s)})


@bp.route("/api/swing/check", methods=["POST"])
def check_against_chart():
    """Compute the toolkit for ticker/date with the given (possibly unsaved)
    settings and compare with values read off the user's thinkorswim chart."""
    body = request.get_json(silent=True) or {}
    ticker = str(body.get("ticker") or "").strip().upper()
    date = str(body.get("date") or "").strip()
    if not ticker or not date:
        return jsonify({"ok": False, "errors": ["Enter a ticker and a date."]}), 400
    try:
        dt.date.fromisoformat(date)
    except ValueError:
        return jsonify({"ok": False, "errors": ["Date must be YYYY-MM-DD."]}), 400
    if body.get("values") is not None:
        st, errors = ss.validate(body["values"])
        if errors:
            return jsonify({"ok": False, "errors": errors}), 400
    else:
        st = ss.load()

    try:
        from tradingagents.dataflows.swing_metrics import compute_swing_snapshot
        from tradingagents.dataflows.swing_yfinance import load_split_adjusted
        df = load_split_adjusted(ticker, date)
        if df.empty:
            return jsonify({"ok": False, "errors": [f"No daily bars for {ticker} up to {date}."]}), 400
        snap = compute_swing_snapshot(df, ticker, st)
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "errors": [f"Could not compute: {type(e).__name__}: {e}"]}), 400

    ours = {"ma": snap.ma, "rsi": snap.rsi, "vol_osc": snap.vol_osc / 1000.0}
    rows = [
        {"key": "ma", "label": st.ma_label, "ours": round(ours["ma"], 2)},
        {"key": "rsi", "label": f"RSI {st.rsi_length}", "ours": round(ours["rsi"], 1)},
        {"key": "vol_osc", "label": f"VolumeOsc {st.vol_osc_fast}/{st.vol_osc_slow} (thousands)",
         "ours": round(ours["vol_osc"], 3)},
    ]
    tos = body.get("tos") or {}
    for r in rows:
        raw = tos.get(r["key"])
        try:
            theirs = float(str(raw).replace(",", "")) if raw not in (None, "") else None
        except ValueError:
            theirs = None
        r["theirs"] = theirs
        if theirs is None or not math.isfinite(theirs):
            r["match"] = None
            continue
        diff = ours[r["key"]] - theirs
        r["diff"] = round(diff, 3)
        if r["key"] == "vol_osc":
            pct = abs(diff) / abs(theirs) * 100 if theirs else float("inf")
            r["match"] = pct <= TOLERANCE["vol_osc_pct"]
        else:
            r["match"] = abs(diff) <= TOLERANCE[r["key"]]
    return jsonify({"ok": True, "ticker": ticker, "as_of": snap.as_of,
                    "bars": snap.bars, "rows": rows})


def _clear_toolkit_cache() -> None:
    # Settings are part of the cache key already; clearing just frees memory.
    try:
        from tradingagents.agents.utils.swing_context import swing_toolkit_block
        swing_toolkit_block.cache_clear()
    except Exception:  # noqa: BLE001
        pass
