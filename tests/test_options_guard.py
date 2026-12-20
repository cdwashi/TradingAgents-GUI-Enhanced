"""Guard tests for the MarketAgents Options Analyst.

These fail loudly when an upstream sync forgets to wire "options" into a
table keyed by analyst name (e.g. setup._ANALYST_REPORTS, which upstream's
tool-round cap introduced and which KeyError'd every options run).
"""
import pytest

from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.graph import setup as graph_setup
from tradingagents.graph.trading_graph import TradingAgentsGraph
from gui.agent_map import ANALYSTS


def test_options_in_every_analyst_table():
    assert "options" in graph_setup._ANALYST_REPORTS
    assert graph_setup._ANALYST_REPORTS["options"][0] == "options_report"
    assert "options" in ANALYSTS


@pytest.mark.parametrize("analysts", [
    ["options"],
    ["market", "options"],
    ["market", "social", "news", "fundamentals", "options"],
])
def test_graph_builds_with_options(monkeypatch, analysts):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(llm_provider="ollama", backend_url="http://127.0.0.1:9/v1",
               deep_think_llm="x", quick_think_llm="x")
    TradingAgentsGraph(selected_analysts=analysts, config=cfg)
