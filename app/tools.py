"""MCP-style tool registry.

Tools declare a JSON Schema (same shape an MCP server returns from
tools/list) and are invoked through one validated entry point
(tools/call). The FastAPI layer exposes both over HTTP as JSON-RPC,
mirroring the Model Context Protocol contract.
"""
import ast
import operator
from dataclasses import dataclass
from typing import Callable

from .rag import TfidfIndex


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    fn: Callable[..., object]

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description,
                "inputSchema": self.input_schema}


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("only arithmetic expressions are allowed")


def calculator(expression: str) -> dict:
    return {"expression": expression,
            "result": _eval(ast.parse(expression, mode="eval").body)}


def text_stats(text: str) -> dict:
    words = text.split()
    return {"characters": len(text), "words": len(words),
            "sentences": max(text.count(".") + text.count("!") + text.count("?"), 0)}


class ToolRegistry:
    def __init__(self, index: TfidfIndex) -> None:
        self._tools: dict[str, Tool] = {}
        self.register(Tool(
            "calculator", "Evaluate an arithmetic expression safely (no eval).",
            {"type": "object", "properties": {"expression": {"type": "string"}},
             "required": ["expression"]}, calculator))
        self.register(Tool(
            "text_stats", "Count characters, words and sentences in text.",
            {"type": "object", "properties": {"text": {"type": "string"}},
             "required": ["text"]}, text_stats))
        self.register(Tool(
            "doc_search", "Search the ingested document corpus (TF-IDF RAG).",
            {"type": "object",
             "properties": {"query": {"type": "string"},
                            "top_k": {"type": "integer", "default": 4}},
             "required": ["query"]},
            lambda query, top_k=4: [
                {"doc_id": h.doc_id, "chunk_id": h.chunk_id,
                 "score": h.score, "text": h.text}
                for h in index.search(query, top_k)]))

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def list(self) -> list[dict]:
        return [t.spec() for t in self._tools.values()]

    def call(self, name: str, arguments: dict) -> object:
        tool = self._tools.get(name)
        if tool is None:
            raise KeyError(f"unknown tool: {name}")
        missing = [r for r in tool.input_schema.get("required", [])
                   if r not in arguments]
        if missing:
            raise ValueError(f"missing required arguments: {missing}")
        return tool.fn(**arguments)
