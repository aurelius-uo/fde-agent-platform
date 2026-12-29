"""Offline eval harness: golden cases -> pass rate + latency, measured.

A case passes when every expected keyword appears in the answer
(case-insensitive) and, if `must_cite` is set, at least one citation is
returned. Refusal cases expect the honest-insufficient-information reply.
"""
import json
import time
from pathlib import Path

from .agent import Agent

CASES_PATH = Path(__file__).resolve().parent.parent / "evals" / "cases.json"


def load_cases(path: Path = CASES_PATH) -> list[dict]:
    return json.loads(path.read_text())


def run_evals(agent: Agent, cases: list[dict] | None = None) -> dict:
    cases = cases if cases is not None else load_cases()
    results = []
    for case in cases:
        start = time.perf_counter()
        out = agent.run(case["question"])
        latency_ms = round((time.perf_counter() - start) * 1000, 3)
        answer = out["answer"].lower()
        keywords_ok = all(k.lower() in answer
                          for k in case.get("expect_keywords", []))
        cite_ok = bool(out["citations"]) if case.get("must_cite") else True
        results.append({
            "id": case["id"], "passed": keywords_ok and cite_ok,
            "grounded": out["grounded"], "latency_ms": latency_ms,
            "answer": out["answer"],
        })
    passed = sum(r["passed"] for r in results)
    return {
        "total": len(results), "passed": passed,
        "pass_rate": round(passed / len(results), 4) if results else 0.0,
        "avg_latency_ms": round(sum(r["latency_ms"] for r in results)
                                / len(results), 3) if results else 0.0,
        "results": results,
    }
