"""FastAPI entrypoint. Run: uvicorn app.main:app --reload"""
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .agent import Agent
from .config import settings
from .evals import run_evals
from .rag import TfidfIndex
from .tools import ToolRegistry
from .tracing import tracer

app = FastAPI(title=settings.app_name, version=__version__,
              description="Forward-deployed agent platform: RAG + MCP-style "
                          "tools + grounding gate + evals + tracing.")

index = TfidfIndex()
tools = ToolRegistry(index)
agent = Agent(index, tools)

# Seed corpus shipped with the repo so the demo answers out of the box.
_DOCS = Path(__file__).resolve().parent.parent / "data" / "docs"
if _DOCS.is_dir():
    for path in sorted(_DOCS.glob("*.md")):
        index.ingest(path.stem, path.read_text())


class IngestRequest(BaseModel):
    doc_id: str = Field(min_length=1)
    text: str = Field(min_length=1)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=4, ge=1, le=20)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)


class ToolCallRequest(BaseModel):
    arguments: dict = {}


class McpRequest(BaseModel):
    jsonrpc: str = "2.0"
    id: int | str | None = None
    method: str
    params: dict = {}


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__, "chunks_indexed": len(index),
            "model": agent.llm.name}


@app.post("/ingest")
def ingest(req: IngestRequest) -> dict:
    return {"doc_id": req.doc_id, "chunks": index.ingest(req.doc_id, req.text)}


@app.post("/search")
def search(req: SearchRequest) -> dict:
    return {"hits": [{"doc_id": h.doc_id, "chunk_id": h.chunk_id,
                      "score": h.score, "text": h.text}
                     for h in index.search(req.query, req.top_k)]}


@app.post("/chat")
def chat(req: ChatRequest) -> dict:
    return agent.run(req.question)


@app.get("/tools")
def list_tools() -> dict:
    return {"tools": tools.list()}


@app.post("/tools/{name}")
def call_tool(name: str, req: ToolCallRequest) -> dict:
    try:
        return {"tool": name, "result": tools.call(name, req.arguments)}
    except KeyError as e:
        raise HTTPException(404, str(e)) from e
    except (ValueError, ZeroDivisionError) as e:
        raise HTTPException(422, str(e)) from e


@app.post("/mcp")
def mcp(req: McpRequest) -> dict:
    """JSON-RPC surface mirroring MCP tools/list and tools/call."""
    try:
        if req.method == "tools/list":
            result = {"tools": tools.list()}
        elif req.method == "tools/call":
            result = {"content": tools.call(req.params["name"],
                                            req.params.get("arguments", {}))}
        else:
            raise ValueError(f"unsupported method: {req.method}")
    except (KeyError, ValueError) as e:
        return {"jsonrpc": "2.0", "id": req.id,
                "error": {"code": -32602, "message": str(e)}}
    return {"jsonrpc": "2.0", "id": req.id, "result": result}


@app.get("/traces/{trace_id}")
def get_trace(trace_id: str) -> dict:
    trace = tracer.get(trace_id)
    if trace is None:
        raise HTTPException(404, "trace not found")
    return trace.to_dict()


@app.post("/evals/run")
def evals() -> dict:
    return run_evals(agent)
