# FDE Agent Platform

The FDE Agent Platform is a forward deployed engineering reference system for
shipping customer-facing AI agents into production. It combines retrieval
augmented generation, MCP style tool calling, a grounding validation gate,
offline evals and per-run tracing behind a FastAPI service. Retrieval uses
TF-IDF so the whole system runs offline with no API key.

Retrieval uses TF-IDF over chunked documents so the system runs offline with
no API key. In production the same interface can be backed by a vector
database such as pgvector or Qdrant with embedding models.

Every factual answer must cite the retrieved chunks it came from. A
validation node checks citations and vocabulary overlap with the source
context; if grounding fails, the agent retries once and otherwise returns an
honest insufficient information response instead of hallucinating.
