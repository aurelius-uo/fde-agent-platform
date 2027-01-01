from app.rag import TfidfIndex, chunk_text, tokenize


def test_tokenize_drops_stopwords():
    assert tokenize("The agent and the tool") == ["agent", "tool"]


def test_chunking_overlaps():
    chunks = chunk_text("word " * 400, size=600, overlap=100)
    assert len(chunks) > 1 and all(len(c) <= 600 for c in chunks)


def test_search_ranks_relevant_doc_first():
    idx = TfidfIndex()
    idx.ingest("cats", "Cats are small domesticated mammals that sleep a lot.")
    idx.ingest("rockets", "Rockets use thrust to reach orbit around Earth.")
    hits = idx.search("how do rockets reach orbit")
    assert hits and hits[0].doc_id == "rockets" and hits[0].score > 0


def test_reingest_replaces_document():
    idx = TfidfIndex()
    idx.ingest("doc", "alpha beta gamma")
    idx.ingest("doc", "delta epsilon zeta")
    assert idx.search("alpha") == []
    assert idx.search("delta")[0].doc_id == "doc"


def test_empty_index_returns_no_hits():
    assert TfidfIndex().search("anything") == []
