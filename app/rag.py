"""Dependency-free TF-IDF retrieval.

Chosen so the project runs anywhere with no model download or API key.
The interface (ingest / search returning scored, citable chunks) is the
same one a vector store (pgvector, Qdrant, FAISS) would expose, so the
backend can be swapped without touching the agent.
"""
import math
import re
from collections import Counter
from dataclasses import dataclass, field

_TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an the and or of to in is are was were for on with as by at from "
           "that this it be can you i we our your what how do does".split())


def _stem(token: str) -> str:
    """Crude suffix stemming so 'refund' matches 'refunds'."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower())
            if t not in STOP and len(t) > 1]


def chunk_text(text: str, size: int = 600, overlap: int = 100) -> list[str]:
    text = " ".join(text.split())
    if len(text) <= size:
        return [text] if text else []
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


@dataclass
class Chunk:
    doc_id: str
    chunk_id: str
    text: str
    terms: Counter = field(default_factory=Counter)


@dataclass
class Hit:
    doc_id: str
    chunk_id: str
    text: str
    score: float


class TfidfIndex:
    def __init__(self) -> None:
        self._chunks: list[Chunk] = []

    def __len__(self) -> int:
        return len(self._chunks)

    def ingest(self, doc_id: str, text: str) -> int:
        """Add a document; re-ingesting the same doc_id replaces it."""
        self._chunks = [c for c in self._chunks if c.doc_id != doc_id]
        pieces = chunk_text(text)
        for i, piece in enumerate(pieces):
            self._chunks.append(Chunk(doc_id, f"{doc_id}#{i}", piece,
                                      Counter(tokenize(piece))))
        return len(pieces)

    def _idf(self) -> dict[str, float]:
        df: Counter = Counter()
        for c in self._chunks:
            df.update(c.terms.keys())
        n = max(len(self._chunks), 1)
        return {t: math.log((n + 1) / (d + 1)) + 1.0 for t, d in df.items()}

    def search(self, query: str, top_k: int = 4) -> list[Hit]:
        q = Counter(tokenize(query))
        if not q or not self._chunks:
            return []
        idf = self._idf()
        qvec = {t: c * idf.get(t, 1.0) for t, c in q.items()}
        qnorm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        hits = []
        for c in self._chunks:
            dot = sum(qvec[t] * c.terms.get(t, 0) * idf.get(t, 1.0) for t in qvec)
            if dot <= 0:
                continue
            dnorm = math.sqrt(sum((n * idf.get(t, 1.0)) ** 2
                                  for t, n in c.terms.items())) or 1.0
            hits.append(Hit(c.doc_id, c.chunk_id, c.text,
                            round(dot / (qnorm * dnorm), 4)))
        return sorted(hits, key=lambda h: -h.score)[:top_k]
