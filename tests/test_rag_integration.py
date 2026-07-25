"""
Integration tests — RAG core hardening (Phase 3) exercised through the real
HTTP app: citations with deep links come back on /chat, and a keyword-heavy
query is served correctly through the hybrid (BM25 + vector) path.
"""
import os

os.environ.setdefault("EMBEDDER_PROVIDER", "hashed")
os.environ.setdefault("VECTOR_STORE_PROVIDER", "in-memory")
os.environ.setdefault("INFERENCE_PROVIDER", "template")
os.environ.setdefault("IDENTITY_PROVIDER", "header")

from fastapi.testclient import TestClient

from src.cortexiq.app import app

client = TestClient(app)


def _ingest(domain, filename, content, as_group):
    return client.post(
        "/ingest",
        data={"domain": domain},
        files={"files": (filename, content, "text/markdown")},
        headers={"X-User-Id": f"{as_group}-uploader", "X-User-Groups": as_group},
    )


def test_chat_returns_structured_citations_with_deep_links():
    _ingest("engineering", "batching.md", b"Continuous batching improves GPU utilization in vLLM.", "eng-team")

    resp = client.post(
        "/chat",
        json={"question": "what improves GPU utilization", "domain": "engineering"},
        headers={"X-User-Id": "eng-user", "X-User-Groups": "eng-team"},
    )
    assert resp.status_code == 200
    first_line = resp.text.splitlines()[0]
    payload = first_line[len("data: ") :]
    import json

    preamble = json.loads(payload)
    assert preamble["citations"]
    citation = preamble["citations"][0]
    assert citation["source"] == "batching.md"
    assert citation["domain"] == "engineering"
    assert citation["deep_link"].startswith("/domains/engineering/sources/batching.md#chunk-")


def test_keyword_heavy_query_is_served_via_bm25_side_of_the_fusion():
    # A rare, specific term that a hashed bag-of-words embedder alone is
    # unlikely to place near the query vector — BM25's exact-match signal is
    # what should surface it after fusion + rerank.
    _ingest(
        "engineering",
        "glossary.md",
        b"PagedAttention is the memory management technique introduced by vLLM.",
        "eng-team",
    )
    resp = client.post(
        "/chat",
        json={"question": "PagedAttention", "domain": "engineering"},
        headers={"X-User-Id": "eng-user", "X-User-Groups": "eng-team"},
    )
    assert resp.status_code == 200
    assert "glossary.md" in resp.text


def test_off_topic_question_gets_no_relevant_results_not_a_forced_answer():
    # Regression test for a real bug: an off-topic query used to still get
    # an answer forced out of the "least bad" chunk in the only domain the
    # caller could see, which reads as a malfunction, not as "no leak."
    _ingest("engineering", "batching2.md", b"Continuous batching improves GPU utilization in vLLM.", "eng-team")

    resp = client.post(
        "/chat",
        json={"question": "how many weeks of parental leave do employees get", "domain": "engineering"},
        headers={"X-User-Id": "eng-user", "X-User-Groups": "eng-team"},
    )
    assert resp.status_code == 200
    # Each word streams as its own SSE token event, so check for the phrase's
    # words rather than a contiguous substring across event boundaries.
    assert '"token": "information ' in resp.text
    assert '"token": "access ' in resp.text
    assert "batching2.md" not in resp.text  # no citation forced onto an irrelevant chunk

    preamble_line = resp.text.splitlines()[0]
    import json

    preamble = json.loads(preamble_line[len("data: ") :])
    assert preamble["citations"] == []
    assert preamble["sources"] == []
