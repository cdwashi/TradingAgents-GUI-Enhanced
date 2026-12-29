"""yfinance vendor implementation for options-chain data.

Fetches the live chain, hands the raw frames to options_metrics (pure math),
and returns the finished markdown the analyst reads. yfinance serves LIVE
chains only — there is no historical options endpoint — so the report states
its as-of time explicitly instead of pretending to match a backtest date.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from types import SimpleNamespace
from typing import Annotated

import yfinance as yf

import csv
import logging
import os

from . import market_data, schwab_client, vol_context
from .config import get_config
from .options_metrics import compute_chain_metrics, format_metrics_markdown
from .options_strategy import (build_trade_plan, format_trade_plan_markdown,
                               pick_plan_expiration)
from .stockstats_utils import yf_retry
from .utils import safe_ticker_component

logger = logging.getLogger(__name__)

# Near-dated expiration targets (days out). One near/medium/quarterly view
# gives the debate term-structure without dumping every listed expiry.
_TARGET_DTES = (14, 45, 90)
_MAX_EXPIRATIONS = 3


def _pick_expirations(expirations: list[str], today: datetime) -> list[tuple[str, int]]:
    """Choose up to three expirations nearest the target DTEs (deduped)."""
    dated = []
    for e in expirations:
        try:
            d = datetime.strptime(e, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        dte = (d - today).days
        if dte >= 0:
            dated.append((e, dte))
    if not dated:
        return []
    picked: list[tuple[str, int]] = []
    for target in _TARGET_DTES:
        best = min(dated, key=lambda t: abs(t[1] - target))
        if best not in picked:
            picked.append(best)
        if len(picked) >= _MAX_EXPIRATIONS:
            break
    return sorted(picked, key=lambda t: t[1])


class _YahooChains:
    label = "Yahoo Finance"

    def __init__(self, symbol: str):
        self.symbol, self.ticker = symbol, yf.Ticker(symbol)

    def expirations(self) -> list[str]:
        return yf_retry(lambda: list(self.ticker.options or []))

    def spot(self) -> float | None:
        # Last close from a short history window (robust vs .info).
        hist = yf_retry(lambda: self.ticker.history(period="5d"))
        return None if hist is None or hist.empty else float(hist["Close"].iloc[-1])

    def chain(self, exp: str):
        return yf_retry(lambda: self.ticker.option_chain(exp))


class _SchwabChains:
    """Live Schwab chains in yfinance's shape (``.calls`` / ``.puts``)."""
    label = "Schwab"

    def __init__(self, symbol: str):
        self.symbol, self._spot = symbol, None

    # Anything unusable raises SchwabError, so the whole snapshot is redone
    # from Yahoo instead of reporting "no options" from a format surprise.
    def expirations(self) -> list[str]:
        exps = schwab_client.expirations(self.symbol)
        if not exps:
            raise schwab_client.SymbolError(f"Schwab listed no expirations for {self.symbol}")
        return exps

    def spot(self) -> float | None:
        spot = schwab_client.last_price(self.symbol) or self._spot
        if not spot:
            raise schwab_client.SymbolError(f"Schwab gave no price for {self.symbol}")
        return spot

    def chain(self, exp: str):
        calls, puts, under = schwab_client.option_chain(self.symbol, exp)
        if calls.empty and puts.empty:
            raise schwab_client.SymbolError(f"Schwab chain for {self.symbol} {exp} was empty")
        self._spot = self._spot or under
        return SimpleNamespace(calls=calls, puts=puts)


def get_yfinance_options_chain(
    symbol: Annotated[str, "ticker symbol of the company"],
    expiration: Annotated[str, "optional expiration yyyy-mm-dd; empty = auto near/medium/quarterly"] = "",
) -> str:
    """Options-chain metrics summary for ``symbol``.

    Returns a markdown document with one metrics table per analysed
    expiration (put/call ratios, ATM IV, skew, expected move, max pain,
    OI walls, ATM greeks), then the volatility context and the swing trade
    plan, all computed deterministically. Chains come from Schwab when it is
    connected (live, with greeks), else from Yahoo; a Schwab failure part-way
    redoes the whole snapshot from Yahoo so sources are never mixed.
    """
    symbol = str(symbol).strip().upper()
    if market_data.use_schwab():
        try:
            return _options_snapshot(_SchwabChains(symbol), symbol, expiration)
        except schwab_client.SchwabError as e:
            logger.warning("Schwab chain failed for %s, using Yahoo: %s", symbol, e)
    return _options_snapshot(_YahooChains(symbol), symbol, expiration)


def _options_snapshot(src, symbol: str, expiration: str) -> str:
    expirations = src.expirations()
    if not expirations:
        return f"No listed options found for '{symbol}' (index/ETF symbols may need a different root)."

    now = datetime.now(timezone.utc)
    if expiration:
        try:
            d = datetime.strptime(expiration, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
            return f"Invalid expiration '{expiration}' — use yyyy-mm-dd or leave empty."
        if expiration not in expirations:
            listed = ", ".join(expirations[:12])
            return (f"Expiration '{expiration}' is not listed for {symbol}. "
                    f"Nearest listed: {listed}")
        chosen = [(expiration, max((d - now).days, 0))]
    else:
        chosen = _pick_expirations(expirations, now)

    chains = {}
    for exp, _ in chosen:
        chain = src.chain(exp)
        if chain is not None and not (chain.calls.empty and chain.puts.empty):
            chains[exp] = chain
    spot = src.spot()
    if not spot:
        return f"Could not determine spot price for '{symbol}'."

    blocks = []
    metrics_by_exp = {}
    for exp, dte in chosen:
        chain = chains.get(exp)
        if chain is None:
            blocks.append(f"### {symbol} {exp}: empty chain returned")
            continue
        metrics = compute_chain_metrics(chain.calls, chain.puts, spot, exp, dte)
        metrics_by_exp[exp] = metrics
        blocks.append(format_metrics_markdown(metrics, symbol))

    _append_iv_history(symbol, now, spot, _live_only(metrics_by_exp, chains, spot), src.label)
    if not expiration:
        events = _events(symbol, now)
        plan_md, plan_metrics = _trade_plan_block(src, symbol, expirations, spot, now,
                                                  chains, metrics_by_exp, events)
        blocks.append(_vol_context_block(symbol, now, spot, metrics_by_exp, plan_metrics,
                                         events, src.label))
        blocks.append(plan_md)

    header = (
        f"## Options market snapshot: {symbol}\n"
        f"As-of {now.strftime('%Y-%m-%d %H:%M UTC')} (live chain — options data "
        f"cannot be backdated; treat as current positioning even if the "
        f"analysis trade date differs). Spot: {spot:,.2f}. Data: {src.label}.\n"
    )
    return header + "\n".join(blocks)


def _atm_has_bids(chain, spot: float) -> bool:
    """True when the ATM call and put both have a bid. Closed-market quotes
    without bids give junk IV, which must not go into the IV history."""
    try:
        for side in (chain.calls, chain.puts):
            df = side.dropna(subset=["strike"])
            row = df.loc[(df["strike"] - spot).abs().idxmin()]
            if not (float(row.get("bid") or 0) > 0 and float(row.get("ask") or 0) > 0):
                return False
        return True
    except Exception:  # noqa: BLE001
        return False


def _live_only(metrics_by_exp: dict, chains: dict, spot: float) -> list:
    return [m for exp, m in metrics_by_exp.items()
            if exp in chains and _atm_has_bids(chains[exp], spot)]


def _events(symbol: str, now) -> dict:
    try:
        from .swing_yfinance import event_dates
        return event_dates(symbol, now.strftime("%Y-%m-%d"))
    except Exception:  # noqa: BLE001
        return {}


def _as_date(v):
    try:
        return date.fromisoformat(v) if v else None
    except ValueError:
        return None


def _trade_plan_block(src, symbol, expirations, spot, now, chains, metrics_by_exp, events):
    """(markdown, metrics) for the expiry nearest the target DTE in settings.
    Never raises."""
    try:
        from .swing_settings import load as load_settings
        st = load_settings()
        picked = pick_plan_expiration(expirations, now.date(), st)
        if not picked:
            return "", None
        exp, dte = picked
        chain = chains.get(exp) or src.chain(exp)
        metrics = metrics_by_exp.get(exp) or compute_chain_metrics(
            chain.calls, chain.puts, spot, exp, dte)
        dte = metrics.days_to_exp  # same DTE convention as the metrics tables
        plan = build_trade_plan(chain.calls, chain.puts, spot, exp, dte,
                                metrics.exp_move.get("expected_move_abs"),
                                now.date(), _as_date(events.get("earnings")),
                                _as_date(events.get("ex_dividend")), settings=st)
        return format_trade_plan_markdown(plan, symbol), metrics
    except schwab_client.SchwabError:
        raise
    except Exception as e:  # noqa: BLE001
        logger.warning("trade plan failed for %s: %s", symbol, e)
        return f"_Swing trade plan unavailable ({type(e).__name__})._", None


def _vol_context_block(symbol, now, spot, metrics_by_exp, plan_metrics, events, source) -> str:
    """Volatility context (IV rank, IV vs HV, term structure...). Never raises."""
    try:
        from .context_metrics import hist_vol
        from .swing_metrics import atr as atr_series
        from .swing_settings import load as load_settings
        st = load_settings()
        today = now.strftime("%Y-%m-%d")
        hv = atr_v = None
        try:
            bars, _ = market_data.daily_bars(symbol, today)
            if len(bars) > max(st.hv_length, st.atr_length) + 1:
                hv = float(hist_vol(bars["Close"], st.hv_length).iloc[-1])
                atr_v = float(atr_series(bars["High"], bars["Low"], bars["Close"],
                                         st.atr_length).iloc[-1])
        except Exception as e:  # noqa: BLE001
            logger.warning("bars for vol context failed for %s: %s", symbol, e)
        points = [(m.days_to_exp, (m.atm or {}).get("mean_iv")) for m in metrics_by_exp.values()]
        plan_iv = (plan_metrics.atm or {}).get("mean_iv") if plan_metrics else None
        vc = vol_context.build(points, plan_iv, hv, atr_v, spot, _read_iv_history(symbol), today,
                               source, st.iv_rank_days, st.iv_min_history, events,
                               st.hv_length, st.atr_length)
        return vol_context.format_markdown(vc, symbol)
    except Exception as e:  # noqa: BLE001
        logger.warning("vol context failed for %s: %s", symbol, e)
        return f"_Volatility context unavailable ({type(e).__name__})._"


_IV_FIELDS = ["date", "expiration", "dte", "spot", "atm_iv", "expected_move", "expected_move_pct",
              "source"]


def _iv_history_path(symbol: str) -> str:
    base = os.path.dirname(get_config()["data_cache_dir"].rstrip("/"))
    return os.path.join(base, "iv_history", f"{safe_ticker_component(symbol)}.csv")


def _read_iv_history(symbol: str) -> list[dict]:
    try:
        with open(_iv_history_path(symbol), newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except FileNotFoundError:
        return []


def _append_iv_history(symbol, now, spot, metrics_list, source="Yahoo Finance") -> None:
    """Append today's ATM IV / expected move per expiry to iv_history/<SYM>.csv.

    Builds the IV history that IV rank/percentile and expected-move accuracy
    checks need later. One row per (date, expiration); reruns on the same day
    replace the earlier row. Never raises.
    """
    try:
        path = _iv_history_path(symbol)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        today = now.strftime("%Y-%m-%d")
        rows = []
        if os.path.exists(path):
            with open(path, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        new = []
        for m in metrics_list:
            iv = (m.atm or {}).get("mean_iv")
            em = m.exp_move or {}
            new.append({"date": today, "expiration": m.expiration, "dte": m.days_to_exp,
                        "spot": round(spot, 4),
                        "atm_iv": "" if iv is None else round(iv, 6),
                        "expected_move": "" if em.get("expected_move_abs") is None else round(em["expected_move_abs"], 4),
                        "expected_move_pct": "" if em.get("expected_move_pct") is None else round(em["expected_move_pct"], 6),
                        "source": source})
        keys = {(r["date"], r["expiration"], source) for r in new}
        rows = [r for r in rows
                if (r.get("date"), r.get("expiration"), r.get("source") or "Yahoo Finance") not in keys] + new
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=_IV_FIELDS, restval="")
            w.writeheader()
            w.writerows(rows)
    except Exception as e:  # noqa: BLE001
        logger.warning("IV history append failed for %s: %s", symbol, e)


def record_iv(symbol: str) -> dict:
    """Save today's ATM IV for ``symbol`` (the watchlist's nightly job) and
    return its IV30 / IV rank. Uses Schwab when connected, else Yahoo."""
    symbol = str(symbol).strip().upper()
    srcs = [_SchwabChains(symbol)] if market_data.use_schwab() else []
    srcs.append(_YahooChains(symbol))
    last_err: Exception | None = None
    for src in srcs:
        try:
            now = datetime.now(timezone.utc)
            chosen = _pick_expirations(src.expirations(), now)
            metrics = []
            for exp, dte in chosen:
                ch = src.chain(exp)
                if ch is not None and not ch.calls.empty:
                    metrics.append((exp, dte, ch))
            spot = src.spot()
            if not spot or not metrics:
                raise ValueError("no usable chain")
            ms = [compute_chain_metrics(ch.calls, ch.puts, spot, exp, dte) for exp, dte, ch in metrics]
            live = _live_only({m.expiration: m for m in ms}, {exp: ch for exp, _, ch in metrics}, spot)
            _append_iv_history(symbol, now, spot, live, src.label)
            from .swing_settings import load as load_settings
            st = load_settings()
            vc = vol_context.build([(m.days_to_exp, (m.atm or {}).get("mean_iv")) for m in ms],
                                   None, None, None, spot, _read_iv_history(symbol),
                                   now.strftime("%Y-%m-%d"), src.label, st.iv_rank_days,
                                   st.iv_min_history)
            return {"iv30": vc.iv30, "rank": vc.rank.get("rank"),
                    "percentile": vc.rank.get("percentile"), "days": vc.rank.get("days", 0),
                    "source": src.label}
        except Exception as e:  # noqa: BLE001
            last_err = e
            logger.warning("IV snapshot via %s failed for %s: %s", src.label, symbol, e)
    raise RuntimeError(f"IV snapshot failed: {type(last_err).__name__}")
