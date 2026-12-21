"""User-tunable swing settings: validation, persistence, labels, cache, API."""

import datetime as dt
import json
import os

import pandas as pd
import pytest

from tradingagents.dataflows import swing_settings as ss
from tradingagents.dataflows.swing_metrics import compute_swing_snapshot, format_swing_markdown

AAPL = os.path.join(os.path.dirname(__file__), "data", "aapl_daily_2026-12-18.csv")


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TRADINGAGENTS_GUI_HOME", str(tmp_path))
    return tmp_path


@pytest.fixture
def aapl():
    return pd.read_csv(AAPL, parse_dates=["Date"])


def test_defaults_are_users_thinkorswim_settings():
    d = ss.DEFAULTS
    assert (d.ma_type, d.aema_length, d.aema_hl_length) == ("aema", 20, 7)
    assert (d.rsi_length, d.vol_osc_fast, d.vol_osc_slow) == (14, 14, 28)
    assert (d.plan_dte_min, d.plan_dte_max, d.plan_dte_target) == (21, 60, 45)


def test_validate_rejects_bad_values_and_inconsistent_pairs():
    _, errs = ss.validate({"rsi_length": "abc"})
    assert errs and "RSI length" in errs[0]
    _, errs = ss.validate({"rsi_length": 1})
    assert errs and "between" in errs[0]
    _, errs = ss.validate({"rsi_length": 14.5})
    assert errs
    _, errs = ss.validate({"vol_osc_fast": 30, "vol_osc_slow": 28})
    assert any("fast length" in e for e in errs)
    _, errs = ss.validate({"er_choppy": 0.4, "er_trending": 0.3})
    assert any("choppy" in e for e in errs)
    _, errs = ss.validate({"plan_dte_min": 60, "plan_dte_max": 21})
    assert any("Expiry window" in e for e in errs)
    _, errs = ss.validate({"plan_dte_target": 90})
    assert any("inside the expiry window" in e for e in errs)
    _, errs = ss.validate({"ma_type": "sma"})
    assert errs
    s, errs = ss.validate({"rsi_length": "21", "ma_type": "KAMA", "unknown_key": 5})
    assert not errs and s.rsi_length == 21 and s.ma_type == "kama"


def test_save_load_reset_roundtrip(home):
    assert ss.load() == ss.DEFAULTS
    ss.save({"rsi_length": 10})
    assert json.loads((home / ss.FILE_NAME).read_text())["rsi_length"] == 10
    assert ss.load().rsi_length == 10
    with pytest.raises(ValueError):
        ss.save({"rsi_length": 0})
    assert ss.load().rsi_length == 10          # a failed save leaves the file alone
    assert ss.reset() == ss.DEFAULTS and ss.load() == ss.DEFAULTS


def test_corrupt_or_invalid_file_falls_back_to_defaults(home):
    (home / ss.FILE_NAME).write_text("{not json")
    assert ss.load() == ss.DEFAULTS
    (home / ss.FILE_NAME).write_text(json.dumps({"vol_osc_fast": 50, "vol_osc_slow": 10}))
    assert ss.load() == ss.DEFAULTS
    (home / ss.FILE_NAME).write_text(json.dumps([1, 2]))
    assert ss.load() == ss.DEFAULTS


def test_defaults_still_match_thinkorswim(aapl):
    s = compute_swing_snapshot(aapl, "AAPL", ss.DEFAULTS)
    assert round(s.ma, 2) == 337.36 and round(s.rsi, 1) == 45.4
    assert abs(s.vol_osc / 1000 - 1811.182) / 1811.182 < 0.001
    md = format_swing_markdown(s)
    assert "AdaptiveEMA 20/7 (AEMA)" in md and "Custom settings" not in md


def test_changed_setting_changes_values_and_labels(aapl):
    st = ss.validate({"rsi_length": 5, "vol_osc_fast": 5, "vol_osc_slow": 20,
                      "ma_type": "kama", "vol_avg_length": 30, "atr_length": 10})[0]
    s = compute_swing_snapshot(aapl, "AAPL", st)
    assert round(s.ma, 2) == 336.19                       # KAMA 10/2/30
    assert round(s.rsi, 1) != 45.4
    md = format_swing_markdown(s)
    for label in ("KAMA 10/2/30 (KAMA)", "Price vs KAMA", "RSI 5 (Wilder)",
                  "VolumeOsc 5/20", "Volume vs 30-day avg", "ATR 10", "| KAMA | ER |", "Vol/Avg30",
                  "Custom settings in use", "rsi_length=5"):
        assert label in md, label
    assert "AEMA" not in md and "AdaptiveEMA" not in md and "RSI 14" not in md
    ema = compute_swing_snapshot(aapl, "AAPL", ss.validate({"ma_type": "ema", "ema_length": 10})[0])
    assert format_swing_markdown(ema).count("EMA 10 (EMA)") == 1


def test_min_bars_follows_settings(aapl):
    st = ss.validate({"vol_avg_length": 300})[0]
    assert st.min_bars == 305
    with pytest.raises(ValueError, match="305"):
        compute_swing_snapshot(aapl.tail(200), "AAPL", st)


def test_prompts_follow_settings(home):
    from tradingagents.agents.utils import swing_context as sc
    assert "AdaptiveEMA 20/7" in sc.swing_prompt() and "VolumeOsc 14/28" in sc.swing_prompt()
    assert "21-60 days" in sc.options_plan_prompt()
    ss.save({"ma_type": "kama", "rsi_length": 9, "plan_dte_min": 30, "plan_dte_max": 90,
             "plan_dte_target": 60})
    p = sc.swing_prompt()
    assert "KAMA 10/2/30" in p and "RSI 9" in p and "AEMA" not in p and "AdaptiveEMA" not in p
    assert "30-90 days" in sc.options_plan_prompt() and "nearest 60" in sc.options_plan_prompt()


def test_cache_does_not_serve_stale_settings(home, monkeypatch):
    from tradingagents.agents.utils import swing_context as sc
    calls = []

    def fake(t, d, st=None):
        calls.append(st)
        return f"### Swing toolkit: {t} RSI {st.rsi_length}"
    monkeypatch.setattr("tradingagents.dataflows.swing_yfinance.get_swing_toolkit_markdown", fake)
    sc.swing_toolkit_block.cache_clear()
    assert sc.swing_toolkit_block("T", "2026-12-18").endswith("RSI 14")
    assert sc.swing_toolkit_block("T", "2026-12-18").endswith("RSI 14")
    assert len(calls) == 1                                 # cached while unchanged
    ss.save({"rsi_length": 7})
    assert sc.swing_toolkit_block("T", "2026-12-18").endswith("RSI 7")
    sc.swing_toolkit_block.cache_clear()


def test_options_plan_uses_settings():
    from tradingagents.dataflows.options_strategy import pick_plan_expiration
    today = dt.date(2026, 12, 21)
    exps = ["2027-01-15", "2027-02-05", "2027-03-19"]     # 25, 46, 88 DTE
    assert pick_plan_expiration(exps, today)[0] == "2027-02-05"
    st = ss.validate({"plan_dte_min": 60, "plan_dte_max": 120, "plan_dte_target": 90})[0]
    assert pick_plan_expiration(exps, today, st)[0] == "2027-03-19"


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

@pytest.fixture
def client(home):
    from gui.app import app
    app.testing = True
    return app.test_client()


def test_api_get_save_reset(client, home):
    r = client.get("/api/swing/settings").get_json()
    assert r["values"]["aema_length"] == 20 and r["changed"] == {}
    assert {f["key"] for f in r["fields"]} == set(r["defaults"])
    bad = client.post("/api/swing/settings", json={"values": {"vol_osc_fast": 40}})
    assert bad.status_code == 400 and bad.get_json()["errors"]
    ok = client.post("/api/swing/settings", json={"values": {"rsi_length": 21}}).get_json()
    assert ok["ok"] and ok["changed"] == {"rsi_length": 21}
    assert client.get("/api/swing/settings").get_json()["values"]["rsi_length"] == 21
    assert client.post("/api/swing/settings/reset").get_json()["changed"] == {}
    assert not (home / ss.FILE_NAME).exists()


def test_api_check_against_thinkorswim(client, aapl, monkeypatch):
    monkeypatch.setattr("tradingagents.dataflows.swing_yfinance.load_split_adjusted",
                        lambda t, d: aapl)
    r = client.post("/api/swing/check", json={
        "ticker": "aapl", "date": "2026-12-18",
        "tos": {"ma": "337.36", "rsi": "45.4", "vol_osc": "1,811.182"}}).get_json()
    assert r["ok"] and r["as_of"] == "2026-12-18"
    assert [row["match"] for row in r["rows"]] == [True, True, True]
    r = client.post("/api/swing/check", json={
        "ticker": "AAPL", "date": "2026-12-18", "values": {"ma_type": "kama"},
        "tos": {"ma": "337.36"}}).get_json()
    assert r["rows"][0]["match"] is False and r["rows"][0]["ours"] == 336.19
    assert r["rows"][1]["match"] is None
    assert client.post("/api/swing/check", json={"ticker": "", "date": "x"}).status_code == 400
