"""LLM layer: real OpenAI-compatible endpoint when a key is configured,
otherwise a deterministic extractive mock so demos/tests run offline.

The mock never invents facts: it composes the answer only from retrieved
chunks and cites them, which is exactly the behaviour the grounding
gate in the agent then verifies.
"""
import json
import re
import urllib.request

from .config import settings
from .rag import Hit, tokenize


class MockLLM:
    name = "mock-extractive"

    def generate(self, question: str, hits: list[Hit]) -> str:
        if not hits:
            return ("I don't have enough information in the indexed documents "
                    "to answer that.")
        # Extractive QA: pick the sentences from each chunk that best
        # overlap the question, instead of blindly taking chunk prefixes.
        q_terms = set(tokenize(question))
        lines = []
        for h in hits[:3]:
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", h.text)
                         if len(s.strip()) > 20]
            ranked = sorted(sentences,
                            key=lambda s: -len(q_terms & set(tokenize(s))))
            picked = [s for s in ranked[:2]
                      if q_terms & set(tokenize(s))] or ranked[:1]
            if picked:
                lines.append(f"{' '.join(picked)} [{h.chunk_id}]")
        return " ".join(lines)


class OpenAICompatibleLLM:
    name = settings.llm_model

    def generate(self, question: str, hits: list[Hit]) -> str:
        context = "\n\n".join(f"[{h.chunk_id}] {h.text}" for h in hits) or "(none)"
        payload = {
            "model": settings.llm_model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content":
                 "Answer only from the context. Cite chunk ids like [doc#0]. "
                 "If the context is insufficient, say so plainly."},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
        }
        req = urllib.request.Request(
            f"{settings.llm_base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {settings.llm_api_key}"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.load(resp)
        return data["choices"][0]["message"]["content"]


def get_llm():
    return OpenAICompatibleLLM() if settings.llm_api_key else MockLLM()
