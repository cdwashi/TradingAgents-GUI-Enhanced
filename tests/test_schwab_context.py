"""Schwab market data (offline, mocked), data-source fallback, context
indicators, volatility context, watchlist and their API routes."""

import datetime as dt
import json
import math
import os
import stat
import time

import numpy as np
import pandas as pd
import pytest

from tradingagents.dataflows import market_data, schwab_client as sc, vol_context, watchlist
from tradingagents.dataflows import swing_settings as ss
from tradingagents.dataflows.context_metrics import (compute_context, dmi_adx, format_context_markdown,
                                                     hist_vol, squeeze_series, to_weekly)

AAPL = os.path.join(os.path.dirname(__file__), "data", "aapl_daily_2026-12-18.csv")


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TRADINGAGENTS_GUI_HOME", str(tmp_path))
    monkeypatch.delenv(sc.KEY_ENV, raising=False)
    monkeypatch.delenv(sc.SECRET_ENV, raising=False)
    sc._state.update(cooldown_until=0.0, last_error="")
    return tmp_path


@pytest.fixture
def aapl():
    return pd.read_csv(AAPL, parse_dates=["Date"])


@pytest.fixture
def creds(monkeypatch):
    monkeypatch.setenv(sc.KEY_ENV, "k" * 32)
    monkeypatch.setenv(sc.SECRET_ENV, "s" * 16)


def _token(home, issued_ago=0.0, access_ok=True):
    now = time.time()
    (home / sc.TOKEN_FILE).write_text(json.dumps({
        "access_token": "AT", "refresh_token": "RT",
        "expires_at": now + (1500 if access_ok else -10),
        "refresh_issued_at": now - issued_ago}))


class _Resp:
    def __init__(self, code, body):
        self.status_code, self._body = code, body

    def json(self):
        return self._body


# ---------------------------------------------------------------------------
# Schwab client
# ---------------------------------------------------------------------------

def test_not_configured_means_yahoo(home):
    assert not sc.configured() and not sc.available()
    assert sc.status()["connected"] is False
    assert market_data.active_source() == market_data.YAHOO


def test_code_from_redirect_is_url_decoded():
    url = "https://127.0.0.1/?code=C0.abc%40&session=xyz"
    assert sc.code_from_redirect(url) == "C0.abc@"
    with pytest.raises(sc.SchwabError):
        sc.code_from_redirect("https://127.0.0.1/?session=xyz")


def test_exchange_saves_private_token_and_status_hides_it(home, creds, monkeypatch):
    seen = {}

    def post(url, data, timeout, headers):
        seen.update(url=url, data=data, auth=headers["Authorization"])
        return _Resp(200, {"access_token": "AT", "refresh_token": "RT", "expires_in": 1800})
    monkeypatch.setattr(sc.requests, "post", post)
    st = sc.exchange_redirect("https://127.0.0.1/?code=abc%40&session=s")
    assert seen["data"] == {"grant_type": "authorization_code", "code": "abc@",
                            "redirect_uri": "https://127.0.0.1"}
    assert seen["url"].endswith("/v1/oauth/token") and seen["auth"].startswith("Basic ")
    assert st["connected"] and 167 < st["hours_left"] <= 168
    assert "RT" not in json.dumps(st) and "AT" not in json.dumps(st)
    mode = stat.S_IMODE(os.stat(home / sc.TOKEN_FILE).st_mode)
    assert mode == 0o600
    assert sc.available()


def test_refresh_keeps_seven_day_clock(home, creds, monkeypatch):
    _token(home, issued_ago=3 * 86400, access_ok=False)
    monkeypatch.setattr(sc.requests, "post",
                        lambda *a, **k: _Resp(200, {"access_token": "AT2", "expires_in": 1800}))
    assert sc._access_token() == "AT2"
    tok = json.loads((home / sc.TOKEN_FILE).read_text())
    assert tok["refresh_token"] == "RT" and time.time() - tok["refresh_issued_at"] > 2.9 * 86400


def test_expired_login_is_not_available(home, creds):
    _token(home, issued_ago=7 * 86400 - 1800)       # inside the 1-hour safety margin
    assert not sc.status()["connected"] and not sc.available()


def test_failure_starts_cooldown_and_falls_back(home, creds, monkeypatch, aapl):
    _token(home)
    monkeypatch.setattr(sc.requests, "get", lambda *a, **k: _Resp(500, {}))
    monkeypatch.setattr("tradingagents.dataflows.swing_yfinance.load_split_adjusted",
                        lambda t, d: aapl)
    df, src = market_data.daily_bars("AAPL", "2026-12-18")
    assert src == market_data.YAHOO and len(df) == len(aapl)
    assert not sc.available() and "HTTP 500" in sc.status()["last_error"]


def test_candles_dates_use_new_york_day():
    # Schwab daily candles are stamped at local midnight: 2026-12-18 00:00 CST = 06:00 UTC.
    ms = int(pd.Timestamp("2026-12-18 06:00", tz="UTC").timestamp() * 1000)
    df = sc.candles_to_frame({"candles": [
        {"open": 1, "high": 2, "low": 0.5, "close": 1.5, "volume": 100, "datetime": ms}]})
    assert df["Date"].iloc[0] == pd.Timestamp("2026-12-18")
    assert list(df.columns) == ["Date", "Open", "High", "Low", "Close", "Volume"]


def test_chain_parsing_percent_iv_and_sentinels():
    contract = lambda k, iv, bid: {"strikePrice": k, "bid": bid, "ask": bid + 0.1, "last": bid,  # noqa: E731
                                   "totalVolume": 5, "openInterest": 50, "volatility": iv,
                                   "delta": 0.5, "gamma": 0.01, "theta": -0.05, "vega": 0.2}
    cmap = {"2027-02-05:46": {"200.0": [contract(200.0, 31.5, 5.0)],
                              "210.0": [contract(210.0, -999.0, 2.0)]},
            "2027-03-19:88": {"200.0": [contract(200.0, 29.0, 7.0)]}}
    df = sc._side_frame(cmap, "2027-02-05")
    assert list(df["strike"]) == [200.0, 210.0]
    assert df["impliedVolatility"].iloc[0] == pytest.approx(0.315)
    assert math.isnan(df["impliedVolatility"].iloc[1])


def test_schwab_bars_used_and_cached(home, creds, monkeypatch, aapl, tmp_path):
    _token(home)
    calls = []

    def fake_hist(sym, start, end):
        calls.append(sym)
        return aapl[["Date", "High", "Low", "Close", "Volume"]].assign(Open=aapl["Close"])
    monkeypatch.setattr(sc, "price_history_daily", fake_hist)
    monkeypatch.setattr(market_data, "get_config", lambda: {"data_cache_dir": str(tmp_path / "cache")})
    df, src = market_data.daily_bars("aapl", "2026-12-01")
    assert src == market_data.SCHWAB and df["Date"].max() <= pd.Timestamp("2026-12-01")
    market_data.daily_bars("AAPL", "2026-12-18")
    assert calls == ["AAPL"]                      # second call served from the cache
    ss.save({"data_source": "yahoo"})
    assert market_data.active_source() == market_data.YAHOO


def test_options_snapshot_falls_back_whole_when_schwab_fails(home, creds, monkeypatch):
    from tradingagents.dataflows import options_yfinance as oy
    _token(home)
    calls = pd.DataFrame({"strike": [95.0, 100.0, 105.0], "lastPrice": [6, 3, 1], "bid": [5.9, 2.9, .9],
                          "ask": [6.1, 3.1, 1.1], "volume": [1, 1, 1], "openInterest": [100] * 3,
                          "impliedVolatility": [.3, .3, .3]})
    puts = calls.assign(bid=[.9, 2.9, 5.9], ask=[1.1, 3.1, 6.1], lastPrice=[1, 3, 6])

    class Boom(oy._SchwabChains):
        def expirations(self):
            raise sc.SchwabError("down")

    class Fake(oy._YahooChains):
        def __init__(self, symbol):
            self.symbol = symbol

        def expirations(self):
            today = dt.date.today()
            return [(today + dt.timedelta(days=d)).isoformat() for d in (14, 45, 90)]

        def spot(self):
            return 100.0

        def chain(self, exp):
            from types import SimpleNamespace
            return SimpleNamespace(calls=calls, puts=puts)
    monkeypatch.setattr(oy, "_SchwabChains", Boom)
    monkeypatch.setattr(oy, "_YahooChains", Fake)
    monkeypatch.setattr(oy, "_events", lambda s, n: {})
    monkeypatch.setattr(oy, "get_config", lambda: {"data_cache_dir": str(home / "cache")})
    monkeypatch.setattr(market_data, "daily_bars", lambda s, d: (_ for _ in ()).throw(ValueError("x")))
    out = oy.get_yfinance_options_chain("TEST")
    assert "Data: Yahoo Finance." in out and "Schwab" not in out.split("Data:")[1][:20]
    assert vol_context.VOL_HEADER in out and "### Swing trade plan:" in out
    assert out.index(vol_context.VOL_HEADER) < out.index("### Swing trade plan:")
    rows = oy._read_iv_history("TEST")
    assert rows and {r["source"] for r in rows} == {"Yahoo Finance"}
    from tradingagents.agents.utils.swing_context import extract_plan_block
    blk = extract_plan_block(out)
    assert blk.startswith(vol_context.VOL_HEADER) and "### Swing trade plan:" in blk


# ---------------------------------------------------------------------------
# Context indicators
# ---------------------------------------------------------------------------

def test_hist_vol_matches_definition(aapl):
    lr = np.log(aapl["Close"] / aapl["Close"].shift(1)).iloc[-20:]
    expect = lr.std(ddof=0) * math.sqrt(252) * 100
    assert hist_vol(aapl["Close"], 20).iloc[-1] == pytest.approx(expect)


def test_adx_bounds_and_direction():
    n = 120
    up = pd.Series(np.linspace(100, 160, n))
    _, _, adx = dmi_adx(up + 1, up - 1, up, 14)
    pdi, mdi, _ = dmi_adx(up + 1, up - 1, up, 14)
    assert adx.iloc[-1] > 50 and pdi.iloc[-1] > mdi.iloc[-1]
    assert adx.dropna().between(0, 100).all()


def test_squeeze_detects_compression():
    rng = np.random.default_rng(1)
    wild = 100 + np.cumsum(rng.normal(0, 2, 60))
    calm = wild[-1] + rng.normal(0, 0.05, 40)
    c = pd.Series(np.r_[wild, calm])
    hi, lo = c + 1.5, c - 1.5            # wide ranges keep Keltner wide
    sq = squeeze_series(hi, lo, c, 20, 2.0, 1.5)
    assert sq["on"].iloc[-1] and not sq["on"].iloc[30]


def test_weekly_bars_end_friday(aapl):
    wk = to_weekly(aapl)
    assert (wk["Date"].dt.weekday == 4).all() and wk["Close"].iloc[-1] == aapl["Close"].iloc[-1]


def test_context_snapshot_and_markdown(aapl):
    spy = aapl.copy()
    vix = aapl[["Date"]].assign(Close=22.0)
    c = compute_context(aapl, "AAPL", spy=spy, vix=vix,
                        events={"earnings": "2027-01-29", "days_to_earnings": 42,
                                "ex_dividend": None, "days_to_ex_div": None})
    assert c.rs["long_diff"] == pytest.approx(0.0) and c.regime["vix_read"].startswith("elevated")
    md = format_context_markdown(c, "Schwab")
    for s in ("### Market context: AAPL", "Weekly AdaptiveEMA 20/7", "ADX 14", "Squeeze",
              "Historical volatility 20", "Relative strength vs SPY", "VIX 22.0",
              "42 days", "inside your 21-60 day option window", "Data: Schwab"):
        assert s in md, s
    hist = compute_context(aapl, "AAPL", events={"historical": True})
    assert "analysis date is in the past" in format_context_markdown(hist)


def test_context_short_history_does_not_raise(aapl):
    c = compute_context(aapl.tail(30), "AAPL")
    assert c.notes and format_context_markdown(c)


# ---------------------------------------------------------------------------
# Volatility context
# ---------------------------------------------------------------------------

def test_iv30_variance_time_interpolation():
    v = vol_context.iv_at([(14, 0.40), (45, 0.30)])
    w14, w45 = 0.16 * 14, 0.09 * 45
    assert v == pytest.approx(math.sqrt((w14 + (w45 - w14) * 16 / 31) / 30))
    assert vol_context.iv_at([(90, 0.3)]) is None            # too far from 30 days
    assert vol_context.iv_at([(25, 0.3)]) == 0.3


def test_iv_rank_needs_history_and_ignores_other_source():
    rows = []
    base = dt.date(2026, 11, 1)
    for i in range(25):
        d = (base + dt.timedelta(days=i)).isoformat()
        rows.append({"date": d, "dte": 30, "atm_iv": 0.20 + i * 0.01, "source": "Schwab"})
        rows.append({"date": d, "dte": 30, "atm_iv": 0.90, "source": "Yahoo Finance"})
    vc = vol_context.build([(14, 0.35), (45, 0.35)], 0.35, 25.0, 3.0, 100.0, rows,
                           "2026-11-30", "Schwab", 365, 20)
    assert vc.rank["days"] == 26 and vc.rank["high"] == pytest.approx(0.44)
    assert 0 <= vc.rank["rank"] <= 100
    few = vol_context.build([(30, 0.3)], 0.3, None, None, 100.0, rows[:10], "2026-11-30",
                            "Schwab", 365, 20)
    md = vol_context.format_markdown(few, "X")
    assert few.rank["rank"] is None and "building history" in md and "6 of 20 days" in md


# ---------------------------------------------------------------------------
# Watchlist + API
# ---------------------------------------------------------------------------

def test_watchlist_validation_and_due(home):
    cfg = watchlist.save("aapl, msft  nvda,AAPL")
    assert cfg["tickers"] == ["AAPL", "MSFT", "NVDA"]
    with pytest.raises(ValueError):
        watchlist.save("AAPL, ../etc")
    with pytest.raises(ValueError):
        watchlist.save("AAPL", run_time_et="25:00")
    et = watchlist.ET
    tue_early = dt.datetime(2026, 12, 29, 15, 0, tzinfo=et)
    tue_late = dt.datetime(2026, 12, 29, 17, 0, tzinfo=et)
    sat = dt.datetime(2027, 1, 2, 17, 0, tzinfo=et)
    assert not watchlist._due(tue_early, cfg, {})
    assert watchlist._due(tue_late, cfg, {})
    assert not watchlist._due(tue_late, cfg, {"date": "2026-12-29"})
    assert not watchlist._due(sat, cfg, {})


def test_watchlist_scan_saves_rows_and_errors(home, monkeypatch):
    watchlist.save("AAA, BBB")
    monkeypatch.setattr(market_data, "daily_bars", lambda s, d: (pd.DataFrame(), "Yahoo Finance"))

    def one(t, today, spy=None, vix=None):
        if t == "BBB":
            raise ValueError("no data")
        return {"ticker": t, "alerts": ["RSI 75 overbought"]}
    monkeypatch.setattr(watchlist, "scan_one", one)
    monkeypatch.setattr(watchlist.time, "sleep", lambda s: None)
    res = watchlist.run_scan()
    assert [r["ticker"] for r in res["rows"]] == ["AAA"] and "BBB" in res["errors"][0]
    assert watchlist.last_scan()["rows"][0]["alerts"] == ["RSI 75 overbought"]


@pytest.fixture
def client(home):
    from gui.app import app
    app.testing = True
    return app.test_client()


def test_api_schwab_status_and_credentials(client, home, monkeypatch):
    from gui import swing_routes
    from gui.env_store import EnvStore
    store = EnvStore(home / ".env")
    monkeypatch.setattr(swing_routes, "_env_store", lambda: store)
    r = client.get("/api/schwab/status").get_json()
    assert r["ok"] and not r["configured"] and not r["connected"]
    assert client.post("/api/schwab/credentials", json={}).status_code == 400
    r = client.post("/api/schwab/credentials",
                    json={"app_key": "K" * 32, "app_secret": "S" * 16}).get_json()
    assert r["configured"] and "K" * 32 not in json.dumps(r)
    assert store.display([sc.KEY_ENV, sc.SECRET_ENV])[sc.KEY_ENV]["is_secret"]
    url = client.get("/api/schwab/authorize").get_json()["url"]
    assert url.startswith("https://api.schwabapi.com/v1/oauth/authorize?client_id=")
    assert "redirect_uri=https%3A%2F%2F127.0.0.1" in url
    bad = client.post("/api/schwab/connect", json={"redirect_url": "nope nope"})
    assert bad.status_code == 400
    assert client.get("/api/schwab/diagnose").status_code == 400


def test_api_watchlist(client, home):
    assert client.get("/api/watchlist").get_json()["config"]["tickers"] == []
    assert client.post("/api/watchlist/run", json={}).status_code == 400
    bad = client.post("/api/watchlist", json={"tickers": "A$B"})
    assert bad.status_code == 400
    ok = client.post("/api/watchlist", json={"tickers": "spy qqq", "run_time_et": "17:05"}).get_json()
    assert ok["config"] == {"tickers": ["SPY", "QQQ"], "enabled": True, "run_time_et": "17:05"}


def test_settings_new_fields_and_choice_validation(home):
    s, errs = ss.validate({"data_source": "YAHOO", "adx_length": "10"})
    assert not errs and s.data_source == "yahoo" and s.adx_length == 10
    assert ss.validate({"data_source": "bloomberg"})[1]
    assert ss.validate({"rs_short": 80, "rs_long": 63})[1]


def test_bad_symbol_does_not_start_cooldown(home, creds, monkeypatch):
    _token(home)
    monkeypatch.setattr(sc.requests, "get", lambda *a, **k: _Resp(400, {}))
    with pytest.raises(sc.SymbolError):
        sc.price_history_daily("$VIX", dt.date(2026, 12, 1), dt.date(2026, 12, 18))
    assert sc.available() and sc.status()["last_error"] == ""


def test_schwab_format_surprise_falls_back_to_yahoo(home, creds, monkeypatch):
    from tradingagents.dataflows import options_yfinance as oy
    _token(home)
    monkeypatch.setattr(sc, "expirations", lambda s: [])          # e.g. renamed field
    called = []
    monkeypatch.setattr(oy, "_options_snapshot",
                        lambda src, s, e: (called.append(src.label), src.expirations(), "ok")[-1])
    monkeypatch.setattr(oy, "_YahooChains", type("Y", (), {
        "label": "Yahoo Finance", "__init__": lambda self, s: None,
        "expirations": lambda self: ["2027-01-15"]}))
    assert oy.get_yfinance_options_chain("AAPL") == "ok"
    assert called == ["Schwab", "Yahoo Finance"]


def test_iv_history_skips_closed_market_quotes():
    from types import SimpleNamespace
    from tradingagents.dataflows import options_yfinance as oy
    live = pd.DataFrame({"strike": [95.0, 100.0], "bid": [5.0, 2.0], "ask": [5.2, 2.2]})
    dead = live.assign(bid=[0.0, 0.0])
    ch_live = SimpleNamespace(calls=live, puts=live)
    ch_dead = SimpleNamespace(calls=live, puts=dead)
    assert oy._atm_has_bids(ch_live, 100.0) and not oy._atm_has_bids(ch_dead, 100.0)
    m = {"a": "MA", "b": "MB"}
    assert oy._live_only(m, {"a": ch_live, "b": ch_dead}, 100.0) == ["MA"]
