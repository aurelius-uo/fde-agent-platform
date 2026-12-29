import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    app_name: str = "FDE Agent Platform"
    # If set, an OpenAI-compatible chat endpoint is used; otherwise a
    # deterministic extractive mock LLM keeps the demo fully offline.
    llm_api_key: str | None = os.getenv("OPENAI_API_KEY") or None
    llm_base_url: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    top_k: int = int(os.getenv("RAG_TOP_K", "4"))
    min_score: float = float(os.getenv("RAG_MIN_SCORE", "0.05"))


settings = Settings()
