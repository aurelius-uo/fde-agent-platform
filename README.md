# FDE Agent Platform

A forward-deployed-engineering reference system: a customer-facing AI agent
that answers from **your documents with citations**, calls **MCP-style
tools**, refuses when it has no evidence, and ships with **evals, tracing,
Docker and CI** — the production scaffolding that separates a demo from a
deployment.

Runs fully offline with no API key (deterministic extractive mock LLM +
TF-IDF retrieval). Set `OPENAI_API_KEY` to swap in any OpenAI-compatible
model without code changes.

## Architecture

```
                ┌──────────────────────────────────────────────┐
  POST /chat ─► │ Agent graph (LangGraph-style state machine)  │
                │                                              │
                │  plan ─► retrieve ─► generate ─► validate ─► answer
                │            ▲                        │        │
                │            └── retry once ◄─────────┘        │
                │                 (grounding gate failed)      │
                │  plan ─► tool:calculator ──────────► answer  │
                └──────┬───────────────┬──────────────┬────────┘
                       │               │              │
                 TF-IDF RAG      MCP-style tools    Tracing
                 (chunked,       (JSON Schema,      (span timings
                  citable)        tools/list+call)   per node)
```

- **Agent** (`app/agent.py`) — explicit `AgentState`, named nodes
  (plan / retrieve / tool / generate / validate), conditional retry edge.
  Same node/edge semantics as a LangGraph `StateGraph`; nodes are pure
  functions of state and lift into LangGraph unchanged.
- **Grounding gate** — a factual answer must cite retrieved chunk ids and
  share vocabulary with the source context. Fail → retry with a wider net →
  still fail → honest "not enough information" instead of hallucinating.
- **RAG** (`app/rag.py`) — dependency-free TF-IDF with chunking, overlap and
  light stemming. The `ingest`/`search` interface mirrors a vector store,
  so pgvector/Qdrant + embeddings drop in behind it.
- **Tools** (`app/tools.py`) — MCP contract: each tool declares a JSON
  Schema, exposed via `GET /tools`, `POST /tools/{name}` and a JSON-RPC
  `POST /mcp` surface (`tools/list`, `tools/call`). Includes a safe
  AST-based calculator (no `eval`), text stats and document search.
- **Evals** (`app/evals.py`, `evals/cases.json`) — golden cases covering
  grounded RAG answers, tool routing and refusal behaviour; reports pass
  rate and measured latency. Runs in CI on every push.
- **Tracing** (`app/tracing.py`) — every run returns a trace id with
  per-node span timings (`GET /traces/{id}`); swap the in-memory store for
  OpenTelemetry/LangSmith/Phoenix in production.

## Quickstart

```bash
pip install -r requirements-dev.txt
uvicorn app.main:app --reload        # http://localhost:8000/docs
# or
docker compose up --build
```

```bash
curl localhost:8000/health
curl -X POST localhost:8000/chat -H 'content-type: application/json' \
  -d '{"question": "How does the platform prevent hallucinating answers?"}'
curl -X POST localhost:8000/ingest -H 'content-type: application/json' \
  -d '{"doc_id": "faq", "text": "Refunds are processed within five business days."}'
curl -X POST localhost:8000/mcp -H 'content-type: application/json' \
  -d '{"id": 1, "method": "tools/call",
       "params": {"name": "calculator", "arguments": {"expression": "17*6+4"}}}'
curl -X POST localhost:8000/evals/run
```

## Measured results (this repo, offline mock model)

Verified locally on 2026-12-29 — reproduce with `make test` / `make evals`:

| Check | Result |
|---|---|
| Unit + API tests (`pytest`) | **15 passed** |
| Golden eval cases | **5 / 5 passed** (grounding, retrieval, deployment, tool routing, refusal) |
| Eval latency | ~0.5 ms average per case locally (mock model, in-process; not a production benchmark) |

No production traffic, cost or accuracy claims are made: with a real LLM
and corpus, re-run the eval harness and report those numbers.

## Configuration

See `.env.example`. Key variables: `OPENAI_API_KEY` (unset = offline mock),
`OPENAI_BASE_URL`, `LLM_MODEL`, `RAG_TOP_K`, `RAG_MIN_SCORE`.

## Project layout

```
app/        agent graph, RAG, tools, LLM layer, evals, tracing, FastAPI app
data/docs/  seed corpus so the demo answers out of the box
evals/      golden eval cases
tests/      pytest suite (RAG, agent, tools, API, evals)
scripts/    run_evals.py
Dockerfile / docker-compose.yml / .github/workflows/ci.yml
```

## Roadmap

- Embedding retrieval (pgvector) + hybrid search and reranking
- Real LangGraph runtime with checkpointing and human-in-the-loop approval
- Streaming responses, auth, rate limiting, per-tenant corpora
- OpenTelemetry export; evals against a live LLM in CI (nightly)
- Kubernetes manifests / Helm chart beyond single-container Compose

## Author

Subham Sekhar Roul — Generative AI / Forward Deployed Engineer.
GitHub: [@aurelius-uo](https://github.com/aurelius-uo)
