"""
L3 contract tests (spec section 8) — pin the shape of every endpoint in the
API contract (spec section 6) so a refactor can't silently change a response
shape a client (frontend, Slack bot, MCP server) depends on.
"""
import os

os.environ.setdefault("EMBEDDER_PROVIDER", "hashed")
os.environ.setdefault("VECTOR_STORE_PROVIDER", "in-memory")
os.environ.setdefault("INFERENCE_PROVIDER", "template")
os.environ.setdefault("IDENTITY_PROVIDER", "header")

import json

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


def test_health_contract():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body.keys() >= {"status", "providers", "domains_registered", "chunks_indexed"}
    assert body["providers"].keys() >= {"embedder", "vector_store", "identity"}


def test_domains_contract():
    resp = client.get("/domains")
    assert resp.status_code == 200
    domains = resp.json()["domains"]
    assert domains
    for d in domains:
        assert d.keys() >= {"name", "owner_group", "description", "acl", "sensitivity", "sources"}
        assert isinstance(d["acl"], list)
        assert isinstance(d["sources"], list)


def test_ingest_contract():
    resp = _ingest("engineering", "contract_test.md", b"Contract test content.", "eng-team")
    assert resp.status_code == 200
    body = resp.json()
    assert body.keys() >= {"domain", "ingested", "total_chunks"}
    assert body["ingested"][0].keys() >= {"file", "chunks", "chunks_with_pii_redacted"}


def test_ingest_error_contract_unknown_domain():
    resp = _ingest("not-a-real-domain", "x.md", b"x", "eng-team")
    assert resp.status_code == 404
    assert "detail" in resp.json()


def test_chat_sse_preamble_contract():
    _ingest("engineering", "contract_chat.md", b"Contract test content for chat.", "eng-team")
    resp = client.post(
        "/chat",
        json={"question": "contract test content", "domain": "engineering"},
        headers={"X-User-Id": "eng-user", "X-User-Groups": "eng-team"},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    lines = [line for line in resp.text.splitlines() if line]  # SSE's "\n\n" separator leaves blank lines
    preamble = json.loads(lines[0][len("data: ") :])
    assert preamble.keys() >= {"sources", "citations", "principal"}
    for citation in preamble["citations"]:
        assert citation.keys() == {"source", "domain", "deep_link"}

    assert lines[-1] == "data: [DONE]"
    token_events = [json.loads(line[len("data: ") :]) for line in lines[1:-1]]
    assert all("token" in e for e in token_events)


def test_chat_error_contract_missing_question():
    resp = client.post(
        "/chat", json={"domain": "engineering"}, headers={"X-User-Id": "eng-user", "X-User-Groups": "eng-team"}
    )
    assert resp.status_code == 400
    assert "detail" in resp.json()


def test_audit_contract():
    resp = client.get("/audit", headers={"X-User-Id": "exec", "X-User-Groups": "leadership"})
    assert resp.status_code == 200
    body = resp.json()
    assert "entries" in body
    if body["entries"]:
        entry = body["entries"][0]
        assert entry.keys() >= {
            "timestamp", "subject", "groups", "question",
            "domains_queried", "sources", "egress", "inference_provider",
        }
        assert entry["egress"].keys() == {"allowed", "tier", "reason", "redactions_applied"}
