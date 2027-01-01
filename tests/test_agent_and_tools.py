import pytest

from app.agent import Agent
from app.rag import TfidfIndex
from app.tools import ToolRegistry, calculator


@pytest.fixture()
def agent():
    idx = TfidfIndex()
    idx.ingest("guide", "The grounding gate requires every factual answer "
                        "to cite retrieved chunks, preventing hallucinating.")
    return Agent(idx, ToolRegistry(idx))


def test_calculator_is_safe_and_correct():
    assert calculator("2 * (3 + 4)")["result"] == 14
    with pytest.raises(ValueError):
        calculator("__import__('os').system('echo hi')")


def test_tool_registry_validation():
    reg = ToolRegistry(TfidfIndex())
    assert {t["name"] for t in reg.list()} == {"calculator", "text_stats", "doc_search"}
    with pytest.raises(KeyError):
        reg.call("nope", {})
    with pytest.raises(ValueError):
        reg.call("calculator", {})


def test_agent_routes_arithmetic_to_tool(agent):
    out = agent.run("calculate 17 * 6 + 4")
    assert out["route"] == "calculator" and "106" in out["answer"]
    assert out["grounded"] is True


def test_agent_answers_with_citations(agent):
    out = agent.run("How does the grounding gate prevent hallucinating?")
    assert out["grounded"] is True
    assert out["citations"] and "[guide#0]" in out["answer"]
    assert [s["name"] for s in out["trace"]["spans"]] == [
        "plan", "retrieve", "generate", "validate"]


def test_agent_refuses_when_no_context(agent):
    out = agent.run("What is the stock price of a Mars mining colony?")
    assert "don't have enough information" in out["answer"].lower()
    assert out["citations"] == []
