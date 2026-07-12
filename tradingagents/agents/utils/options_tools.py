from langchain_core.tools import tool
from typing import Annotated
from tradingagents.dataflows.interface import route_to_vendor
from .tool_guard import tool_safe


@tool
@tool_safe
def get_options_chain(
    symbol: Annotated[str, "ticker symbol of the company"],
    expiration: Annotated[str, "optional expiration date yyyy-mm-dd; leave empty to auto-select near/medium/quarterly expirations"] = "",
) -> str:
    """
    Retrieve an options-market metrics summary for a ticker: put/call ratios,
    ATM implied volatility, IV skew, expected move (ATM straddle), max pain,
    open-interest walls and ATM greeks — computed per expiration.
    Uses the configured options_data vendor (live chain; cannot be backdated).
    Args:
        symbol (str): Ticker symbol, e.g. AAPL, NVDA
        expiration (str): Optional yyyy-mm-dd expiration. Empty = auto-select
            approximately 2-week, 6-week and quarterly expirations.
    Returns:
        str: Markdown metrics tables, one per analysed expiration.
    """
    if not symbol or not str(symbol).strip():
        return "<tool-error: missing ticker symbol — call again with the ticker.>"
    return route_to_vendor("get_options_chain", str(symbol).strip().upper(),
                           str(expiration or "").strip())
