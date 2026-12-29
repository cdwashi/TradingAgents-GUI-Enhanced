"""Hooks that put the swing toolkit into the Market Analyst.

Kept outside ``market_analyst.py`` (an upstream file) so upstream syncs only
ever conflict on a couple of one-line calls.
"""

from __future__ import annotations

import functools
import logging

logger = logging.getLogger(__name__)

def _settings():
    from tradingagents.dataflows import swing_settings
    return swing_settings.load()


def swing_prompt(st=None) -> str:
    """Instructions for the Market Analyst, worded from the current settings so
    the prompt never contradicts the table."""
    st = st or _settings()
    m = st.ma_short
    return f"""

The user is a SWING TRADER (stocks and options, daily candles, positions held for weeks) who works in thinkorswim. Their core toolkit is the {st.ma_label} trend line ({m}, the line on their chart), the Kaufman efficiency ratio ({st.er_length}), OBV, the volume oscillator (VolumeOsc {st.vol_osc_fast}/{st.vol_osc_slow}), volume vs its {st.vol_avg_length}-day average, and RSI {st.rsi_length}. The block below was computed in code to match their thinkorswim studies. Treat its numbers as authoritative: quote them exactly and never recompute them. Lead your report with this toolkit:
- Trend: {m} direction and slope, any turn, price vs {m} and when it last crossed. Use the efficiency ratio to judge whether the {m} signal is trustworthy (trending) or noise (choppy).
- Momentum: RSI level and regime (above/below 50), and any divergence from price.
- Volume: whether volume, the volume oscillator and OBV confirm the move, using the OBV read given.
- A swing-trade read: what a long or short setup needs from here, a {m}-based stop level, and how far it is in ATR.
- Bigger picture, from the **Market context** table that follows the toolkit: does the weekly trend agree with the daily {m}? Is ADX saying the trend is strong enough to trade? Is a squeeze building or firing? Is the stock leading or lagging SPY, and is the market regime (SPY vs its long average, VIX) supportive? Flag earnings or ex-dividend dates that fall inside a typical hold.
Only then add other indicators from the list above where they add something new (choose up to 4 more).
The standard indicator tool uses its own fixed settings (its `rsi` is always RSI 14, for example). Quote toolkit values with the toolkit's labels, and if you cite a tool value, label it with the tool's settings; never present one as the other.

PRE-COMPUTED SWING TOOLKIT:
"""


@functools.lru_cache(maxsize=64)
def _cached_block(ticker: str, trade_date: str, st, source: str = "") -> str:
    from tradingagents.dataflows.swing_yfinance import get_swing_toolkit_markdown
    return get_swing_toolkit_markdown(ticker, trade_date, st)


def swing_toolkit_block(ticker: str, trade_date: str) -> str:
    """Toolkit + market-context markdown for (ticker, date) under the current
    settings and data source. Both are part of the cache key, so a change
    (or connecting Schwab) applies to the next analysis. Never raises: a data failure must not take the analyst down."""
    try:
        from tradingagents.dataflows.market_data import active_source
        return _cached_block(ticker, trade_date, _settings(), active_source())
    except Exception as e:  # noqa: BLE001
        logger.warning("swing toolkit failed for %s %s: %s", ticker, trade_date, e)
        return f"_Swing toolkit unavailable for {ticker} on {trade_date} ({type(e).__name__}); use the standard indicators._"


swing_toolkit_block.cache_clear = _cached_block.cache_clear  # type: ignore[attr-defined]


def swing_prompt_section(ticker: str, trade_date: str) -> str:
    return swing_prompt() + swing_toolkit_block(ticker, trade_date)


def with_swing_table(report: str, ticker: str, trade_date: str) -> str:
    """Prepend the computed table to the finished report, so the exact numbers
    survive regardless of how the model transcribes them."""
    if not report:
        return report
    block = swing_toolkit_block(ticker, trade_date)
    if block.startswith("_Swing toolkit unavailable"):
        return report
    return block + "\n\n---\n\n" + report


# ---------------------------------------------------------------------------
# Options trade plan: Options Analyst report -> Portfolio Manager
# ---------------------------------------------------------------------------

PLAN_HEADER = "### Swing trade plan:"
VOL_HEADER = "### Volatility context:"   # emitted just before the plan (vol_context.py)

def options_plan_prompt(st=None) -> str:
    st = st or _settings()
    lo, hi = st.plan_dte_min, st.plan_dte_max
    return f"""

Before the plan, a **Volatility context** table says whether options are cheap or expensive: IV rank/percentile (once enough history is saved), IV vs historical volatility, the implied daily move vs ATR, the term structure, and the next earnings/ex-dividend dates. Start **Trade planning** with one sentence on what it implies: high IV rank or IV well above HV favours selling premium (covered calls, credit spreads); low IV rank or IV below HV favours buying it (long options, debit spreads); backwardation or earnings inside the expiry means event risk.

The tool output also ends with a **Swing trade plan** table for the user's strategies (long calls, long puts, covered calls, debit and credit vertical spreads), priced from the chain for an expiry about {lo}-{hi} days out (nearest {st.plan_dte_target}) because they hold positions for weeks. Add a section **Trade planning** that, for each strategy in the table, says in one or two sentences whether it suits the current read: compare breakevens with the expected move, judge premium and theta cost, and repeat every warning (earnings or ex-dividend before expiry, thin markets, closed-market quotes). Use only the strikes and numbers in the table. The tables are copied into your report automatically, so do not reproduce them."""


def extract_plan_block(text: str) -> str:
    """The volatility context + '### Swing trade plan' blocks from a tool
    output or report, or ''."""
    if not text or PLAN_HEADER not in text:
        return ""
    start = text.index(PLAN_HEADER)
    vol = text.rfind(VOL_HEADER, 0, start)
    block = text[vol if vol != -1 else start:]
    end = block.find("_Covered-call returns assume")
    if end != -1:
        end = block.find("\n", end)
        block = block[: end if end != -1 else len(block)]
    return block.strip()


def plan_from_messages(messages) -> str:
    """Latest trade-plan block in the analyst's tool messages, or ''."""
    for m in reversed(messages or []):
        content = getattr(m, "content", "")
        if isinstance(content, str) and PLAN_HEADER in content:
            return extract_plan_block(content)
    return ""


def with_plan_table(report: str, messages) -> str:
    if not report:
        return report
    block = plan_from_messages(messages)
    return (block + "\n\n---\n\n" + report) if block else report


def pm_options_section(state) -> str:
    """Context for the Portfolio Manager; empty when the Options Analyst
    didn't run or produced no plan."""
    block = extract_plan_block(state.get("options_report") or "")
    if not block:
        return ""
    return (
        "\n**Options trade plan** (computed from the live chain; the user swing trades "
        "stocks and options, holding for weeks):\n" + block +
        "\nFill `options_trade_idea`: pick at most ONE candidate from this table "
        "that fits your rating and thesis and the volatility context (buy premium when it is "
        "cheap, sell it when it is expensive), giving the strategy, exact strikes and expiry, "
        "and the key risk; or say none fits and why. Never invent strikes or prices "
        "that are not in the table.\n"
    )
