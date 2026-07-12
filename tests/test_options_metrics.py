"""Unit tests for the deterministic options metrics.

The fixture chain is small enough to verify every expected value by hand —
the point of these tests is that the numbers the LLM reads are *provably*
right, because the LLM never recomputes them.
"""

import math

import pandas as pd
import pytest

from tradingagents.dataflows.options_metrics import (
    atm_iv,
    atm_strike,
    bs_greeks,
    compute_chain_metrics,
    expected_move,
    format_metrics_markdown,
    iv_skew,
    max_pain,
    oi_walls,
    put_call_ratios,
)

SPOT = 101.0


@pytest.fixture()
def calls():
    return pd.DataFrame({
        "strike":            [90.0, 100.0, 110.0],
        "lastPrice":         [11.5,   5.2,   0.9],
        "bid":               [11.0,   4.0,   0.8],
        "ask":               [12.0,   6.0,   1.0],
        "volume":            [10,     200,   40],
        "openInterest":      [100,    500,   1000],
        "impliedVolatility": [0.40,   0.30,  0.28],
    })


@pytest.fixture()
def puts():
    return pd.DataFrame({
        "strike":            [90.0, 100.0, 110.0],
        "lastPrice":         [0.4,    4.1,   9.8],
        "bid":               [0.3,    3.0,   9.5],
        "ask":               [0.5,    5.0,  10.5],
        "volume":            [100,    100,   50],
        "openInterest":      [800,    250,   200],
        "impliedVolatility": [0.35,   0.32,  0.30],
    })


def test_put_call_ratios(calls, puts):
    r = put_call_ratios(calls, puts)
    # volumes: puts 250 / calls 250 = 1.0 ; OI: 1250 / 1600 = 0.78125
    assert r["volume_pcr"] == pytest.approx(1.0)
    assert r["oi_pcr"] == pytest.approx(0.78125)
    assert r["call_volume"] == 250 and r["put_volume"] == 250
    assert r["call_oi"] == 1600 and r["put_oi"] == 1250


def test_pcr_zero_denominator(puts):
    empty = pd.DataFrame({c: [] for c in puts.columns})
    r = put_call_ratios(empty, puts)
    assert r["volume_pcr"] is None and r["oi_pcr"] is None


def test_atm_strike_and_iv(calls, puts):
    assert atm_strike(calls, SPOT) == 100.0
    r = atm_iv(calls, puts, SPOT)
    assert r["strike"] == 100.0
    assert r["call_iv"] == pytest.approx(0.30)
    assert r["put_iv"] == pytest.approx(0.32)
    assert r["mean_iv"] == pytest.approx(0.31)


def test_iv_skew(calls, puts):
    # put target 95.95 -> nearest put strike 100 (IV .32)
    # call target 106.05 -> nearest call strike 110 (IV .28)
    r = iv_skew(calls, puts, SPOT)
    assert r["otm_put_iv"] == pytest.approx(0.32)
    assert r["otm_call_iv"] == pytest.approx(0.28)
    assert r["skew"] == pytest.approx(0.04)


def test_expected_move(calls, puts):
    # ATM call mid (4+6)/2=5.0 ; ATM put mid (3+5)/2=4.0 ; straddle 9.0
    r = expected_move(calls, puts, SPOT)
    assert r["straddle_mid"] == pytest.approx(9.0)
    assert r["expected_move_pct"] == pytest.approx(9.0 / SPOT)


def test_expected_move_falls_back_to_last_price(calls, puts):
    # Empty book -> lastPrice fallback: 5.2 + 4.1 = 9.3
    calls.loc[calls["strike"] == 100.0, ["bid", "ask"]] = 0.0
    puts.loc[puts["strike"] == 100.0, ["bid", "ask"]] = 0.0
    r = expected_move(calls, puts, SPOT)
    assert r["straddle_mid"] == pytest.approx(9.3)


def test_max_pain(calls, puts):
    # Hand-computed intrinsic payouts: k=90 -> 6500, k=100 -> 3000, k=110 -> 7000
    assert max_pain(calls, puts) == 100.0


def test_oi_walls(calls, puts):
    r = oi_walls(calls, puts, top=2)
    assert r["call_walls"][0] == {"strike": 110.0, "oi": 1000}
    assert r["call_walls"][1] == {"strike": 100.0, "oi": 500}
    assert r["put_walls"][0] == {"strike": 90.0, "oi": 800}


def test_nan_handling(calls, puts):
    calls.loc[0, "volume"] = float("nan")
    calls.loc[0, "openInterest"] = float("nan")
    r = put_call_ratios(calls, puts)
    assert r["call_volume"] == 240   # NaN treated as 0
    assert r["call_oi"] == 1500


def test_bs_greeks_sanity():
    g = bs_greeks(spot=SPOT, strike=100.0, iv=0.31, t_years=30 / 365, is_call=True)
    # Slightly ITM call ~30 DTE: delta in the high 0.5s, gamma positive,
    # theta negative, vega positive.
    assert 0.50 < g["delta"] < 0.65
    assert g["gamma"] > 0
    assert g["theta_day"] < 0
    assert g["vega"] > 0
    p = bs_greeks(spot=SPOT, strike=100.0, iv=0.31, t_years=30 / 365, is_call=False)
    assert p["delta"] == pytest.approx(g["delta"] - 1.0)


def test_bs_greeks_degenerate_inputs():
    g = bs_greeks(spot=0, strike=100, iv=0.3, t_years=0.1, is_call=True)
    assert all(v is None for v in g.values())
    g = bs_greeks(spot=100, strike=100, iv=None, t_years=0.1, is_call=True)
    assert all(v is None for v in g.values())


def test_compute_and_format_end_to_end(calls, puts):
    m = compute_chain_metrics(calls, puts, SPOT, "2026-08-21", 40)
    assert m.max_pain == 100.0
    assert m.exp_move["straddle_mid"] == pytest.approx(9.0)
    md = format_metrics_markdown(m, "TEST")
    # The table the LLM reads carries the hand-checked numbers.
    assert "TEST options — expiration 2026-08-21" in md
    assert "±9.00" in md
    assert "| Max pain | 100.00 |" in md
    assert "31.0%" in md  # ATM mean IV
