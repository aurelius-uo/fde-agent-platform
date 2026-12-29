"""LangGraph-style agent: explicit state, named nodes, conditional edges.

    plan ──► retrieve ──► (tool?) ──► generate ──► validate ──► done
                  ▲                                        │
                  └──────────── retry once ◄───────────────┘ (grounding failed)

Implemented as a small state machine with the same node/edge semantics
as a LangGraph StateGraph, so it runs with zero heavy dependencies;
each node is a pure function of AgentState and can be lifted into
LangGraph unchanged. Every node execution is traced.
"""
import re
from dataclasses import dataclass, field

from .config import settings
from .llm import get_llm
from .rag import Hit, TfidfIndex, tokenize
from .tools import ToolRegistry
from .tracing import tracer

_ARITHMETIC = re.compile(r"^[\d\s\.\+\-\*/\(\)%]+$")


@dataclass
class AgentState:
    question: str
    route: str = "rag"               # rag | calculator
    hits: list[Hit] = field(default_factory=list)
    tool_result: object = None
    answer: str = ""
    grounded: bool = False
    attempts: int = 0


class Agent:
    def __init__(self, index: TfidfIndex, tools: ToolRegistry) -> None:
        self.index = index
        self.tools = tools
        self.llm = get_llm()

    # --- nodes ---------------------------------------------------------
    def _plan(self, s: AgentState) -> AgentState:
        q = s.question.strip().lower()
        expr = re.sub(r"^(calculate|compute|what is)\s+", "", q).rstrip("?")
        if _ARITHMETIC.match(expr) and any(c.isdigit() for c in expr):
            s.route, s.question = "calculator", expr
        return s

    def _retrieve(self, s: AgentState) -> AgentState:
        s.hits = [h for h in self.index.search(s.question, settings.top_k)
                  if h.score >= settings.min_score]
        return s

    def _tool(self, s: AgentState) -> AgentState:
        s.tool_result = self.tools.call("calculator", {"expression": s.question})
        s.answer = f"{s.tool_result['expression']} = {s.tool_result['result']:g}"
        s.grounded = True
        return s

    def _generate(self, s: AgentState) -> AgentState:
        s.attempts += 1
        s.answer = self.llm.generate(s.question, s.hits)
        return s

    def _validate(self, s: AgentState) -> AgentState:
        """Grounding gate: a factual answer must cite retrieved chunks and
        share vocabulary with them; an honest refusal always passes."""
        if not s.hits:
            s.grounded = "don't have enough information" in s.answer.lower() \
                or "insufficient" in s.answer.lower()
            return s
        cited = any(f"[{h.chunk_id}]" in s.answer for h in s.hits)
        answer_terms = set(tokenize(s.answer))
        context_terms = set()
        for h in s.hits:
            context_terms.update(tokenize(h.text))
        overlap = len(answer_terms & context_terms) / max(len(answer_terms), 1)
        s.grounded = cited and overlap >= 0.3
        return s

    # --- graph ---------------------------------------------------------
    def run(self, question: str) -> dict:
        trace = tracer.start()
        s = AgentState(question=question)
        with tracer.span(trace, "plan"):
            s = self._plan(s)
        if s.route == "calculator":
            with tracer.span(trace, "tool:calculator"):
                s = self._tool(s)
        else:
            while True:
                with tracer.span(trace, "retrieve", attempt=s.attempts + 1):
                    s = self._retrieve(s)
                with tracer.span(trace, "generate", model=self.llm.name):
                    s = self._generate(s)
                with tracer.span(trace, "validate"):
                    s = self._validate(s)
                if s.grounded or s.attempts >= 2:
                    break
                # Conditional edge: grounding failed -> retry with wider net.
                s.question = question  # reset; retrieve uses larger top_k below
                settings_top_k = settings.top_k * 2
                s.hits = self.index.search(s.question, settings_top_k)
            if not s.grounded and s.hits:
                s.answer = ("I found related documents but could not produce a "
                            "reliably grounded answer. Sources: "
                            + ", ".join(h.chunk_id for h in s.hits))
        return {
            "answer": s.answer,
            "route": s.route,
            "grounded": s.grounded,
            "citations": [{"doc_id": h.doc_id, "chunk_id": h.chunk_id,
                           "score": h.score} for h in s.hits],
            "tool_result": s.tool_result,
            "model": self.llm.name,
            "trace": trace.to_dict(),
        }
