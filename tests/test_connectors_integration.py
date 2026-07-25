"""
Integration tests — connector SDK (Phase 6) exercised through the real HTTP
app and the actual demo domain configs in config/domains/. "legal" is
configured with a Confluence source and no "upload" source, specifically to
exercise the non-upload path.
"""
import os

os.environ.setdefault("EMBEDDER_PROVIDER", "hashed")
os.environ.setdefault("VECTOR_STORE_PROVIDER", "in-memory")
os.environ.setdefault("INFERENCE_PROVIDER", "template")
os.environ.setdefault("IDENTITY_PROVIDER", "header")

from fastapi.testclient import TestClient

from src.cortexiq.app import app

client = TestClient(app)


def test_domains_endpoint_lists_legal_with_confluence_source():
    resp = client.get("/domains")
    domains = {d["name"]: d for d in resp.json()["domains"]}
    assert "legal" in domains
    assert domains["legal"]["sources"] == ["confluence"]
    assert domains["engineering"]["sources"] == ["upload"]


def test_ingest_upload_rejected_for_domain_without_upload_source():
    resp = client.post(
        "/ingest",
        data={"domain": "legal"},
        files={"files": ("contract.md", b"contract text", "text/markdown")},
        headers={"X-User-Id": "legal-user", "X-User-Groups": "legal-team"},
    )
    assert resp.status_code == 400
    assert "upload" in resp.json()["detail"]


def test_sync_surfaces_not_implemented_as_501_not_a_crash():
    resp = client.post("/ingest/legal/sync", headers={"X-User-Id": "legal-user", "X-User-Groups": "legal-team"})
    assert resp.status_code == 501
    assert "ConfluenceConnector" in resp.json()["detail"]
    assert "base_url" in resp.json()["detail"]  # actionable, not just "not implemented"


def test_sync_requires_owner_group():
    resp = client.post("/ingest/legal/sync", headers={"X-User-Id": "eng-user", "X-User-Groups": "eng-team"})
    assert resp.status_code == 403


def test_sync_unknown_domain_404():
    resp = client.post(
        "/ingest/not-a-real-domain/sync", headers={"X-User-Id": "x", "X-User-Groups": "eng-team"}
    )
    assert resp.status_code == 404


def test_sync_rejected_for_domain_with_only_upload_source():
    resp = client.post("/ingest/engineering/sync", headers={"X-User-Id": "eng-user", "X-User-Groups": "eng-team"})
    assert resp.status_code == 400
    assert "no non-upload sources" in resp.json()["detail"]
