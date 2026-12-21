"""Swing toolkit: indicator maths, snapshot reads, options trade plan, PM wiring."""
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from tradingagents.dataflows import swing_metrics as sm
from tradingagents.dataflows.options_strategy import (
    build_trade_plan, format_trade_plan_markdown, pick_plan_expiration)
from tradingagents.agents.schemas import PortfolioDecision, PortfolioRating, render_pm_decision
from tradingagents.agents.utils.rating import parse_rating
from tradingagents.agents.utils import swing_context as sc


# --------------------------------------------------------------------------- KAMA / ER

def test_kama_hand_checked():
    # er_len=3, fast=2, slow=30 on 10, 11, 12, 13, 12
    # bars 0-2 = price (thinkorswim seeding)
    # bar 3: ER = 3/3 = 1 -> sc = (2/3)^2 = 0.444444 -> 12 + 0.444444*(13-12) = 12.444444
    # bar 4: ER = 1/3 -> sc = (1/3*(2/3-2/31) + 2/31)^2 = 0.0703487
    #        -> 12.444444 + 0.0703487*(12-12.444444) = 12.413178
    k = sm.kama(pd.Series([10.0, 11, 12, 13, 12]), er_len=3, fast=2, slow=30)
    assert k.tolist()[:3] == [10.0, 11.0, 12.0]
    assert k.iloc[3] == pytest.approx(12.444444, abs=1e-6)
    assert k.iloc[4] == pytest.approx(12.413178, abs=1e-6)


def test_efficiency_ratio_extremes():
    assert sm.efficiency_ratio(pd.Series(np.arange(30.0))).iloc[-1] == pytest.approx(1.0)
    assert sm.efficiency_ratio(pd.Series([5.0] * 30)).iloc[-1] == 0.0
    zigzag = pd.Series([10.0, 11] * 15)          # 10 bars apart = same price: net 0
    assert sm.efficiency_ratio(zigzag).iloc[-1] == 0.0
    drift = pd.Series([10.0, 11, 10.5, 11.5, 11, 12, 11.5, 12.5, 12, 13, 12.5])
    # net 12.5-10 = 2.5; path = 5 up-moves of 1 + 5 down-moves of 0.5 = 7.5 -> 1/3
    assert sm.efficiency_ratio(drift).iloc[-1] == pytest.approx(2.5 / 7.5)


def _walk(n=1200, seed=1):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, n)))
    return pd.DataFrame({
        "Date": pd.bdate_range("2021-01-04", periods=n),
        "Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close,
        "Volume": rng.integers(1_000_000, 3_000_000, n).astype(float),
    })


def test_kama_rsi_match_stockstats_on_long_history():
    """Seeding differs (thinkorswim: price; stockstats: SMA) but converges."""
    stockstats = pytest.importorskip("stockstats")
    df = _walk()
    s = stockstats.wrap(df.rename(columns=str.lower).copy())
    assert sm.kama(df.Close).iloc[-1] == pytest.approx(s["close_10,2,30_kama"].iloc[-1], rel=1e-6)
    assert sm.rsi(df.Close).iloc[-1] == pytest.approx(s["rsi_14"].iloc[-1], abs=1e-6)


# --------------------------------------------------------------------------- RSI / OBV

def test_rsi_edges():
    assert sm.rsi(pd.Series(np.arange(1.0, 40.0))).iloc[-1] == 100.0
    assert sm.rsi(pd.Series(np.arange(40.0, 1.0, -1))).iloc[-1] == pytest.approx(0.0)
    assert sm.rsi(pd.Series([5.0] * 40)).iloc[-1] == 50.0


def test_obv_signs():
    o = sm.obv(pd.Series([10.0, 11, 11, 10]), pd.Series([100.0, 200, 300, 400]))
    assert o.tolist() == [0.0, 200.0, 200.0, -200.0]


# --------------------------------------------------------------------------- snapshot

def test_snapshot_uptrend_reads():
    n = 300
    close = pd.Series(100 + np.arange(n) * 0.5)
    vol = pd.Series(np.full(n, 1_000_000.0))
    vol.iloc[-1] = 3_000_000.0
    df = pd.DataFrame({"Date": pd.bdate_range("2025-01-01", periods=n), "High": close + 1,
                       "Low": close - 1, "Close": close, "Volume": vol})
    s = sm.compute_swing_snapshot(df, "test")
    assert s.symbol == "TEST" and s.as_of == df.Date.iloc[-1].strftime("%Y-%m-%d")
    assert s.ma_direction == "rising" and s.regime == "trending"
    assert s.price_vs_ma_pct > 0 and s.rsi == 100.0
    assert s.vol_ratio == pytest.approx(3_000_000 / (49 * 1e6 + 3e6) * 50)
    assert s.obv_trend == "rising" and s.obv_signal.startswith("confirming")
    md = sm.format_swing_markdown(s)
    assert "AdaptiveEMA 20/7" in md and "Last 10 bars" in md


def test_snapshot_bearish_divergence():
    n = 120
    close = np.full(n, 100.0)
    close[-25:-5] = np.linspace(100, 110, 20)   # rally on falling OBV ...
    close[-5:] = [108, 106, 107, 105, 111]       # ... new 20-day high at the end
    vol = np.full(n, 1e6)
    vol[-5:] = [5e6, 5e6, 1e5, 5e6, 1e5]        # heavy down days, light up days
    df = pd.DataFrame({"Date": pd.bdate_range("2025-01-01", periods=n), "High": close + 1,
                       "Low": close - 1, "Close": close, "Volume": vol})
    s = sm.compute_swing_snapshot(df, "X")
    assert s.price_at_20d_high and not s.obv_at_20d_high
    assert s.obv_signal.startswith("bearish divergence")


def test_snapshot_needs_history():
    with pytest.raises(ValueError):
        sm.compute_swing_snapshot(_walk(30), "X")


# --------------------------------------------------------------------------- trade plan

def _chain(spot=100.0, stale=False):
    strikes = np.arange(80.0, 125.0, 5.0)
    rows_c, rows_p = [], []
    for k in strikes:
        c = max(spot - k, 0) + 3.0 * np.exp(-abs(k - spot) / 8)
        p = max(k - spot, 0) + 3.0 * np.exp(-abs(k - spot) / 8)
        for rows, v in ((rows_c, c), (rows_p, p)):
            bid, ask = (0.0, 0.0) if stale else (round(v - 0.05, 2), round(v + 0.05, 2))
            rows.append({"strike": k, "bid": bid, "ask": ask, "lastPrice": v,
                         "impliedVolatility": 0.30, "openInterest": 500, "volume": 50})
    return pd.DataFrame(rows_c), pd.DataFrame(rows_p)


TODAY = dt.date(2026, 12, 21)


def _plan(**kw):
    calls, puts = _chain(stale=kw.pop("stale", False))
    return build_trade_plan(calls, puts, 100.0, "2027-02-05", 46, 6.0, TODAY, **kw)


def test_plan_strikes_anchor_on_expected_move():
    plan = _plan()
    by = {c.strategy: c for c in plan.candidates}
    assert by["Covered call"].legs == "Own 100 shares, sell 110 call"      # first strike >= 106
    assert by["Bull call debit spread"].legs == "Buy 100 call / sell 105 call"  # nearest 106
    assert by["Bear put debit spread"].legs == "Buy 100 put / sell 95 put"      # nearest 94
    assert by["Bull put credit spread"].legs == "Buy 85 put / sell 90 put"      # short <= 94
    assert by["Bear call credit spread"].legs == "Buy 115 call / sell 110 call"  # short >= 106
    assert all(c.ok for c in plan.candidates)


def test_plan_numbers_long_call_and_debit_spread():
    by = {c.strategy: c for c in _plan().candidates}
    lc = by["Long call"].numbers
    assert lc["premium"] == pytest.approx(3.0)
    assert lc["breakeven"] == pytest.approx(103.0)
    assert lc["breakeven_vs_em"] == pytest.approx(0.5)
    sp = by["Bull call debit spread"].numbers
    short_mid = 3.0 * np.exp(-5 / 8)
    assert sp["debit"] == pytest.approx(3.0 - short_mid, abs=0.01)
    assert sp["max_profit"] == pytest.approx(5 - sp["debit"])
    assert 0 < sp["debit"] < sp["width"]


def test_plan_rejects_stale_quotes():
    plan = _plan(stale=True)
    assert not any(c.ok for c in plan.candidates)
    assert any("market is probably closed" in w for w in plan.warnings)


def test_plan_event_warnings():
    plan = _plan(earnings=dt.date(2027, 1, 28), ex_dividend=dt.date(2027, 3, 1))
    assert any("Earnings on 2027-01-28" in w for w in plan.warnings)
    assert not any("Ex-dividend" in w for w in plan.warnings)  # after expiry
    md = format_trade_plan_markdown(plan, "TST")
    assert md.startswith("### Swing trade plan: TST 2027-02-05 (46 DTE)")


def test_pick_plan_expiration():
    exps = ["2026-12-31", "2027-01-15", "2027-02-05", "2027-03-19"]
    assert pick_plan_expiration(exps, TODAY) == ("2027-02-05", 46)
    assert pick_plan_expiration(["2026-12-24", "2027-06-18"], TODAY)[0] == "2026-12-24"
    assert pick_plan_expiration([], TODAY) is None


# --------------------------------------------------------------------------- wiring

def test_pm_options_idea_keeps_rating_parseable():
    d = PortfolioDecision(rating=PortfolioRating("Underweight"), executive_summary="x",
                          investment_thesis="y", options_trade_idea="Buy 340 put, 2027-01-29.")
    md = render_pm_decision(d)
    assert md.startswith("**Rating**: Underweight")
    assert "**Options Trade Idea**: Buy 340 put" in md
    assert parse_rating(md) == "Underweight"
    d2 = PortfolioDecision(rating=PortfolioRating("Buy"), executive_summary="x", investment_thesis="y")
    assert "Options Trade Idea" not in render_pm_decision(d2)


def test_plan_block_flows_to_pm():
    calls, puts = _chain()
    md = format_trade_plan_markdown(
        build_trade_plan(calls, puts, 100.0, "2027-02-05", 46, 6.0, TODAY), "TST")
    tool_out = "## Options market snapshot\n...tables...\n" + md

    class Msg:
        content = tool_out
    report = sc.with_plan_table("LLM narrative", [Msg()])
    assert report.startswith("### Swing trade plan: TST") and report.endswith("LLM narrative")
    section = sc.pm_options_section({"options_report": report})
    assert "options_trade_idea" in section and "sell 110 call" in section
    assert "LLM narrative" not in section
    assert sc.pm_options_section({"options_report": "no plan here"}) == ""
    assert sc.pm_options_section({}) == ""


def test_swing_table_prepended_and_failure_safe(monkeypatch):
    sc.swing_toolkit_block.cache_clear()
    monkeypatch.setattr("tradingagents.dataflows.swing_yfinance.get_swing_toolkit_markdown",
                        lambda t, d, *a: "### Swing toolkit: T")
    assert sc.with_swing_table("report", "T", "2026-12-18").startswith("### Swing toolkit: T")
    sc.swing_toolkit_block.cache_clear()

    def boom(t, d, *a):
        raise RuntimeError("network")
    monkeypatch.setattr("tradingagents.dataflows.swing_yfinance.get_swing_toolkit_markdown", boom)
    assert sc.with_swing_table("report", "T", "2026-12-18") == "report"
    assert "unavailable" in sc.swing_prompt_section("T", "2026-12-18")
    sc.swing_toolkit_block.cache_clear()


def test_opex_and_cross_wording():
    assert sm.opex_note(pd.Timestamp("2026-12-18")) == "quarterly options expiration (quad witching)"
    assert sm.opex_note(pd.Timestamp("2027-01-15")) == "monthly options expiration"
    assert sm.opex_note(pd.Timestamp("2026-12-11")) is None   # second Friday
    assert sm.opex_note(pd.Timestamp("2026-12-17")) is None   # Thursday
    n = 120
    close = np.r_[np.linspace(120, 100, n - 1), [125.0]]      # downtrend, then jump above AEMA
    df = pd.DataFrame({"Date": pd.bdate_range("2026-06-01", periods=n), "High": close + 1,
                       "Low": close - 1, "Close": close, "Volume": np.full(n, 1e6)})
    s = sm.compute_swing_snapshot(df, "X")
    assert s.bars_since_ma_cross == 0
    assert "crossed above on the last bar" in sm.format_swing_markdown(s)


# ---------------------------------------------------------------------------
# Parity with the user's thinkorswim readings (AAPL daily, 2026-12-18 close)
# ---------------------------------------------------------------------------

import os as _os

_AAPL = _os.path.join(_os.path.dirname(__file__), "data", "aapl_daily_2026-12-18.csv")


def test_volume_osc_hand_checked():
    import pandas as pd
    from tradingagents.dataflows.swing_metrics import compute_swing_snapshot
    n = 80
    vol = [1000.0] * (n - 14) + [2000.0] * 14   # last 14 bars doubled
    df = pd.DataFrame({
        "Date": pd.bdate_range("2026-01-01", periods=n),
        "High": [101.0] * n, "Low": [99.0] * n,
        "Close": [100.0 + 0.1 * i for i in range(n)], "Volume": vol,
    })
    s = compute_swing_snapshot(df, "TEST")
    # fast avg 2000, slow avg (14*1000 + 14*2000)/28 = 1500
    assert s.vol_osc == 500.0
    assert round(s.vol_osc_pct, 4) == round(500 / 1500 * 100, 4)


def test_thinkorswim_parity_aapl_2026_12_18():
    import pandas as pd
    from tradingagents.dataflows.swing_metrics import compute_swing_snapshot, format_swing_markdown
    df = pd.read_csv(_AAPL, parse_dates=["Date"])
    s = compute_swing_snapshot(df, "AAPL")
    assert s.as_of == "2026-12-18"
    assert round(s.rsi, 1) == 45.4                       # thinkorswim RSI 14: 45.4
    tos_vol_osc_thousands = 1811.182                     # thinkorswim VolumeOsc 14/28 points
    assert abs(s.vol_osc / 1000 - tos_vol_osc_thousands) / tos_vol_osc_thousands < 0.001
    assert "VolumeOsc 14/28" in format_swing_markdown(s)
    assert round(s.ma, 2) == 337.36                     # thinkorswim AdaptiveEMA(close, 20, 7)


def test_adaptive_ema_hand_checked():
    import pandas as pd
    from tradingagents.dataflows import swing_metrics as sm
    c = pd.Series([10.0, 11.0, 12.0])
    h = pd.Series([10.5, 11.5, 12.5]); lo = pd.Series([9.5, 10.5, 11.5])
    a = sm.adaptive_ema(c, h, lo, length=3, hl_len=2)
    # bar0 = 10; bar1: HH 11.5, LL 9.5, |(11-9.5)-(11.5-11)|/2 = 0.5 -> rate 0.5*1.5 = 0.75
    assert a.iloc[1] == 10.0 + 0.75 * 1.0
    # bar2: HH 12.5, LL 10.5, |1.5-0.5|/2 = 0.5 -> rate 0.75
    assert a.iloc[2] == a.iloc[1] + 0.75 * (12.0 - a.iloc[1])
