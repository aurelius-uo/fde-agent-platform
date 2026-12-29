"""Minimal in-process tracing: every agent run gets spans with timings.

Deliberately dependency-free so it works offline; swap the store for
OpenTelemetry / LangSmith / Phoenix in production without changing callers.
"""
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict


@dataclass
class Span:
    name: str
    duration_ms: float
    attributes: dict = field(default_factory=dict)


@dataclass
class Trace:
    trace_id: str
    spans: list[Span] = field(default_factory=list)

    @property
    def total_ms(self) -> float:
        return round(sum(s.duration_ms for s in self.spans), 3)

    def to_dict(self) -> dict:
        return {"trace_id": self.trace_id, "total_ms": self.total_ms,
                "spans": [asdict(s) for s in self.spans]}


class Tracer:
    def __init__(self) -> None:
        self._traces: dict[str, Trace] = {}

    def start(self) -> Trace:
        trace = Trace(trace_id=uuid.uuid4().hex[:16])
        self._traces[trace.trace_id] = trace
        return trace

    @contextmanager
    def span(self, trace: Trace, name: str, **attributes):
        start = time.perf_counter()
        try:
            yield
        finally:
            trace.spans.append(Span(
                name=name,
                duration_ms=round((time.perf_counter() - start) * 1000, 3),
                attributes=attributes,
            ))

    def get(self, trace_id: str) -> Trace | None:
        return self._traces.get(trace_id)


tracer = Tracer()
