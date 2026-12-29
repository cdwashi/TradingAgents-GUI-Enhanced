"""Minimal Charles Schwab Trader API client: MARKET DATA ONLY.

No account, position or order endpoint is implemented here, on purpose.

Login (OAuth, done once a week from the Swing Toolkit tab):
  1. The user opens ``authorize_url()`` and signs in at Schwab.
  2. Schwab redirects the browser to ``https://127.0.0.1/?code=...`` (the page
     fails to load; that's expected). The user pastes that full address into
     the app, and ``exchange_redirect()`` swaps the code for tokens. The code
     is only valid for about 30 seconds.
  3. The access token (30 min) is refreshed automatically; the refresh token
     lasts 7 days, after which the user signs in again. Until then, and on any
     Schwab error, callers fall back to Yahoo Finance.

Secrets: the app key and secret come from the environment (the GUI's .env:
``SCHWAB_APP_KEY`` / ``SCHWAB_APP_SECRET``); tokens live in
``$TRADINGAGENTS_GUI_HOME/schwab_token.json`` (mode 0600). Nothing here logs a
key, secret, token, code or redirect URL.
"""

from __future__ import annotations

import base64
import datetime as dt
import json
import logging
import math
import os
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

import pandas as pd
import requests

logger = logging.getLogger(__name__)

BASE = "https://api.schwabapi.com"
AUTH_URL = BASE + "/v1/oauth/authorize"
TOKEN_URL = BASE + "/v1/oauth/token"
MD = BASE + "/marketdata/v1"
REDIRECT_URI = os.environ.get("SCHWAB_CALLBACK_URL", "https://127.0.0.1")
KEY_ENV, SECRET_ENV = "SCHWAB_APP_KEY", "SCHWAB_APP_SECRET"
TOKEN_FILE = "schwab_token.json"
REFRESH_LIFETIME = 7 * 24 * 3600      # Schwab rejects refresh tokens older than 7 days
REFRESH_MARGIN = 3600                 # treat as expired an hour early
COOLDOWN = 300                        # after a failure, use Yahoo for 5 minutes
TIMEOUT = 20

_lock = threading.RLock()
_state = {"cooldown_until": 0.0, "last_error": "", "last_ok": 0.0}


class SchwabError(RuntimeError):
    pass


class SymbolError(SchwabError):
    """Schwab rejected one symbol (HTTP 400/404). No global cooldown."""


# ---------------------------------------------------------------------------
# Credentials and token storage
# ---------------------------------------------------------------------------

def _home() -> Path:
    h = os.environ.get("TRADINGAGENTS_GUI_HOME")
    return Path(h).expanduser() if h else Path.home() / ".tradingagents"


def token_path() -> Path:
    return _home() / TOKEN_FILE


def _creds() -> tuple[str, str]:
    return os.environ.get(KEY_ENV, "").strip(), os.environ.get(SECRET_ENV, "").strip()


def configured() -> bool:
    k, s = _creds()
    return bool(k and s)


def _load_token() -> dict | None:
    try:
        return json.loads(token_path().read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None


def _save_token(tok: dict) -> None:
    p = token_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=".schwab_token.", suffix=".tmp")
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(tok, f)
        os.replace(tmp, p)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def disconnect() -> None:
    with _lock:
        try:
            token_path().unlink()
        except FileNotFoundError:
            pass
        _state.update(cooldown_until=0.0, last_error="")


def _refresh_expires_at(tok: dict) -> float:
    return float(tok.get("refresh_issued_at", 0)) + REFRESH_LIFETIME


def status() -> dict:
    """Safe to show in the UI: never includes a secret or token."""
    tok = _load_token()
    now = time.time()
    out = {"configured": configured(), "connected": False, "expires_at": None,
           "hours_left": None, "last_error": _state["last_error"],
           "cooling_down": now < _state["cooldown_until"],
           "callback_url": REDIRECT_URI}
    if tok and tok.get("refresh_token"):
        exp = _refresh_expires_at(tok)
        out["expires_at"] = dt.datetime.fromtimestamp(exp, dt.timezone.utc).isoformat(timespec="minutes")
        out["hours_left"] = round(max(exp - now, 0) / 3600, 1)
        out["connected"] = exp - REFRESH_MARGIN > now
    return out


def available() -> bool:
    """True when market data should come from Schwab right now."""
    if not configured() or time.time() < _state["cooldown_until"]:
        return False
    return status()["connected"]


def _fail(msg: str) -> None:
    _state["last_error"] = msg
    _state["cooldown_until"] = time.time() + COOLDOWN
    logger.warning("Schwab market data unavailable, using Yahoo for %ss: %s", COOLDOWN, msg)


# ---------------------------------------------------------------------------
# OAuth
# ---------------------------------------------------------------------------

def authorize_url() -> str:
    key, _ = _creds()
    if not key:
        raise SchwabError("Schwab app key is not set")
    return AUTH_URL + "?" + urlencode({"client_id": key, "redirect_uri": REDIRECT_URI,
                                       "response_type": "code"})


def _token_request(data: dict) -> dict:
    key, secret = _creds()
    if not (key and secret):
        raise SchwabError("Schwab app key/secret are not set")
    basic = base64.b64encode(f"{key}:{secret}".encode()).decode()
    r = requests.post(TOKEN_URL, data=data, timeout=TIMEOUT, headers={
        "Authorization": f"Basic {basic}",
        "Content-Type": "application/x-www-form-urlencoded"})
    if r.status_code != 200:
        # Error bodies from the token endpoint carry no secrets, but keep them short.
        detail = ""
        try:
            j = r.json()
            detail = j.get("error_description") or j.get("error") or ""
        except ValueError:
            pass
        raise SchwabError(f"Schwab token request failed (HTTP {r.status_code}) {detail}".strip())
    return r.json()


def code_from_redirect(url: str) -> str:
    """The ``code`` query value from the pasted redirect address, URL-decoded
    (Schwab codes end in ``@``, which the browser shows as ``%40``)."""
    url = (url or "").strip()
    q = parse_qs(urlparse(url).query)
    code = (q.get("code") or [""])[0]
    if not code and url and not url.lower().startswith("http") and not any(
            ch in url for ch in " ?&/"):
        code = url  # the user pasted just the code
    if not code:
        raise SchwabError("That address has no code in it. Copy the whole address "
                          "from the browser bar after signing in.")
    return code


def exchange_redirect(url: str) -> dict:
    code = code_from_redirect(url)
    with _lock:
        tok = _token_request({"grant_type": "authorization_code", "code": code,
                              "redirect_uri": REDIRECT_URI})
        now = time.time()
        tok["expires_at"] = now + float(tok.get("expires_in", 1800))
        tok["refresh_issued_at"] = now
        _save_token(tok)
        _state.update(cooldown_until=0.0, last_error="")
    return status()


def _access_token() -> str:
    with _lock:
        tok = _load_token()
        if not tok or not tok.get("refresh_token"):
            raise SchwabError("not connected to Schwab")
        if _refresh_expires_at(tok) <= time.time():
            raise SchwabError("Schwab login expired (weekly sign-in needed)")
        if float(tok.get("expires_at", 0)) - 60 > time.time():
            return tok["access_token"]
        new = _token_request({"grant_type": "refresh_token",
                              "refresh_token": tok["refresh_token"]})
        tok["access_token"] = new["access_token"]
        tok["expires_at"] = time.time() + float(new.get("expires_in", 1800))
        # Schwab returns the same refresh token; its 7-day clock does not restart.
        if new.get("refresh_token") and new["refresh_token"] != tok["refresh_token"]:
            tok["refresh_token"] = new["refresh_token"]
        _save_token(tok)
        return tok["access_token"]


def _get(path: str, params: dict) -> dict:
    """GET a market-data path. Raises SchwabError and starts the cooldown on
    any failure, so callers can fall back to Yahoo in one place."""
    try:
        for attempt in range(2):
            r = requests.get(MD + path, params=params, timeout=TIMEOUT,
                             headers={"Authorization": f"Bearer {_access_token()}",
                                      "Accept": "application/json"})
            if r.status_code == 401 and attempt == 0:
                with _lock:  # force a refresh and retry once
                    tok = _load_token() or {}
                    tok["expires_at"] = 0
                    if tok:
                        _save_token(tok)
                continue
            if r.status_code == 429:
                raise SchwabError("Schwab rate limit reached")
            if r.status_code in (400, 404):
                # A bad or unsupported symbol: fall back for this call only,
                # without switching every other call to Yahoo.
                raise SymbolError(f"Schwab {path} returned HTTP {r.status_code} for {params.get('symbol') or params.get('symbols')}")
            if r.status_code != 200:
                raise SchwabError(f"Schwab {path} returned HTTP {r.status_code}")
            _state["last_ok"] = time.time()
            return r.json()
        raise SchwabError("Schwab rejected the access token")
    except SymbolError:
        raise
    except SchwabError as e:
        _fail(str(e))
        raise
    except (requests.RequestException, ValueError) as e:
        _fail(f"{type(e).__name__}")
        raise SchwabError(f"Schwab request failed: {type(e).__name__}") from e


# ---------------------------------------------------------------------------
# Market data
# ---------------------------------------------------------------------------

def _ms(d: dt.date) -> int:
    return int(dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc).timestamp() * 1000)


def candles_to_frame(payload: dict) -> pd.DataFrame:
    """Schwab candles -> Date/Open/High/Low/Close/Volume. A daily candle's
    timestamp is midnight US Central/Eastern of the trading day, so the date
    is taken in New York time (never UTC, which can shift it)."""
    rows = payload.get("candles") or []
    if not rows:
        return pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Volume"])
    df = pd.DataFrame(rows)
    ts = pd.to_datetime(df["datetime"], unit="ms", utc=True).dt.tz_convert("America/New_York")
    out = pd.DataFrame({
        "Date": pd.to_datetime(ts.dt.strftime("%Y-%m-%d")),
        "Open": df["open"].astype(float), "High": df["high"].astype(float),
        "Low": df["low"].astype(float), "Close": df["close"].astype(float),
        "Volume": df["volume"].astype(float),
    })
    return out.drop_duplicates("Date", keep="last").sort_values("Date").reset_index(drop=True)


def price_history_daily(symbol: str, start: dt.date, end: dt.date) -> pd.DataFrame:
    """Daily bars, split-adjusted and not dividend-adjusted (thinkorswim's basis)."""
    payload = _get("/pricehistory", {
        "symbol": symbol, "periodType": "year", "frequencyType": "daily", "frequency": 1,
        "startDate": _ms(start), "endDate": _ms(end + dt.timedelta(days=1)),
        "needExtendedHoursData": "false", "needPreviousClose": "false"})
    return candles_to_frame(payload)


def quotes(symbols: list[str]) -> dict:
    return _get("/quotes", {"symbols": ",".join(symbols), "fields": "quote"})


def last_price(symbol: str) -> float | None:
    q = (quotes([symbol]).get(symbol) or {}).get("quote") or {}
    for k in ("lastPrice", "mark", "closePrice"):
        v = q.get(k)
        if isinstance(v, (int, float)) and v > 0:
            return float(v)
    return None


def expirations(symbol: str) -> list[str]:
    payload = _get("/expirationchain", {"symbol": symbol})
    out = []
    for e in payload.get("expirationList") or []:
        d = str(e.get("expirationDate") or "")[:10]
        if d and d not in out:
            out.append(d)
    return sorted(out)


def _num(v) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return math.nan
    return math.nan if (math.isnan(f) or f <= -999) else f


_CHAIN_COLS = ["strike", "lastPrice", "bid", "ask", "volume", "openInterest",
               "impliedVolatility", "delta", "gamma", "theta", "vega"]


def _side_frame(exp_map: dict, expiration: str) -> pd.DataFrame:
    rows = []
    for key, strikes in (exp_map or {}).items():
        if not str(key).startswith(expiration):
            continue
        for strike, contracts in (strikes or {}).items():
            for c in contracts or []:
                iv = _num(c.get("volatility"))
                rows.append({
                    "strike": _num(c.get("strikePrice", strike)),
                    "lastPrice": _num(c.get("last")),
                    "bid": _num(c.get("bid")), "ask": _num(c.get("ask")),
                    "volume": _num(c.get("totalVolume")),
                    "openInterest": _num(c.get("openInterest")),
                    # Schwab quotes IV in percent; the metrics use decimals.
                    "impliedVolatility": iv / 100.0 if iv > 0 else math.nan,
                    "delta": _num(c.get("delta")), "gamma": _num(c.get("gamma")),
                    "theta": _num(c.get("theta")), "vega": _num(c.get("vega")),
                })
    df = pd.DataFrame(rows, columns=_CHAIN_COLS)
    return df.sort_values("strike").reset_index(drop=True) if not df.empty else df


def option_chain(symbol: str, expiration: str) -> tuple[pd.DataFrame, pd.DataFrame, float | None]:
    """(calls, puts, underlying price) for one expiration, in yfinance's
    column layout so the existing metrics run unchanged."""
    payload = _get("/chains", {"symbol": symbol, "contractType": "ALL",
                               "includeUnderlyingQuote": "true", "strategy": "SINGLE",
                               "fromDate": expiration, "toDate": expiration})
    spot = _num(payload.get("underlyingPrice"))
    if math.isnan(spot):
        spot = _num(((payload.get("underlying") or {}).get("last")))
    return (_side_frame(payload.get("callExpDateMap"), expiration),
            _side_frame(payload.get("putExpDateMap"), expiration),
            None if math.isnan(spot) else spot)


def diagnose(symbol: str = "AAPL") -> dict:
    """Shapes of the live responses (no account data exists in market data).
    Used once after connecting to confirm the field mapping."""
    out: dict = {"status": status()}
    today = dt.date.today()
    try:
        bars = price_history_daily(symbol, today - dt.timedelta(days=30), today)
        out["bars"] = {"rows": len(bars), "last": bars.tail(2).astype(str).to_dict("records")}
    except Exception as e:  # noqa: BLE001
        out["bars_error"] = str(e)
    try:
        exps = expirations(symbol)
        out["expirations"] = exps[:8]
        if exps:
            raw = _get("/chains", {"symbol": symbol, "contractType": "ALL", "strikeCount": 2,
                                   "includeUnderlyingQuote": "true", "fromDate": exps[1 if len(exps) > 1 else 0],
                                   "toDate": exps[1 if len(exps) > 1 else 0]})
            cmap = raw.get("callExpDateMap") or {}
            k1 = next(iter(cmap), None)
            sample = None
            if k1:
                s1 = next(iter(cmap[k1]), None)
                sample = (cmap[k1][s1] or [{}])[0] if s1 else None
            out["chain"] = {"top_keys": sorted(raw.keys()), "exp_key": k1,
                            "underlyingPrice": raw.get("underlyingPrice"),
                            "contract_fields": {k: sample[k] for k in (
                                "strikePrice", "bid", "ask", "last", "totalVolume", "openInterest",
                                "volatility", "delta", "theta", "daysToExpiration", "expirationDate")
                                if sample and k in sample}}
    except Exception as e:  # noqa: BLE001
        out["chain_error"] = str(e)
    try:
        out["last_price"] = last_price(symbol)
    except Exception as e:  # noqa: BLE001
        out["quote_error"] = str(e)
    for sym in ("$VIX", "SPY"):
        try:
            b = price_history_daily(sym, today - dt.timedelta(days=10), today)
            out[f"bars_{sym}"] = len(b)
        except Exception as e:  # noqa: BLE001
            out[f"bars_{sym}_error"] = str(e)
    return out
