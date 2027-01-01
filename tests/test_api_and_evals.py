from fastapi.testclient import TestClient

from app.evals import run_evals
from app.main import agent, app

client = TestClient(app)


def test_health():
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["chunks_indexed"] > 0


def test_ingest_search_chat_flow():
    r = client.post("/ingest", json={"doc_id": "faq",
                                     "text": "Refunds are processed within "
                                             "five business days."})
    assert r.status_code == 200 and r.json()["chunks"] == 1
    hits = client.post("/search", json={"query": "refund timing"}).json()["hits"]
    assert hits and hits[0]["doc_id"] == "faq"
    chat = client.post("/chat", json={"question": "How fast are refunds processed?"}).json()
    assert chat["citations"] and chat["trace"]["trace_id"]
    trace = client.get(f"/traces/{chat['trace']['trace_id']}").json()
    assert trace["spans"]


def test_mcp_jsonrpc_surface():
    listed = client.post("/mcp", json={"id": 1, "method": "tools/list"}).json()
    assert any(t["name"] == "calculator" for t in listed["result"]["tools"])
    called = client.post("/mcp", json={
        "id": 2, "method": "tools/call",
        "params": {"name": "calculator", "arguments": {"expression": "6*7"}}}).json()
    assert called["result"]["content"]["result"] == 42
    bad = client.post("/mcp", json={"id": 3, "method": "nope"}).json()
    assert "error" in bad


def test_unknown_tool_and_trace_404():
    assert client.post("/tools/nope", json={"arguments": {}}).status_code == 404
    assert client.get("/traces/missing").status_code == 404


def test_golden_evals_all_pass():
    report = run_evals(agent)
    assert report["total"] == 5
    assert report["passed"] == 5, report["results"]
    assert report["pass_rate"] == 1.0
