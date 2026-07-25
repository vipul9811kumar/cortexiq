"""
Integration tests — governance rail exercised through the real HTTP app:
ingest-time PII redaction actually strips PII before it's ever embedded or
stored, and the audit log records + gates correctly.
"""
import json
import os
from pathlib import Path

os.environ.setdefault("EMBEDDER_PROVIDER", "hashed")
os.environ.setdefault("VECTOR_STORE_PROVIDER", "in-memory")
os.environ.setdefault("INFERENCE_PROVIDER", "template")
os.environ.setdefault("IDENTITY_PROVIDER", "header")

_TEST_AUDIT_PATH = "./data/audit/test_governance_audit.log"
os.environ["AUDIT_LOG_PATH"] = _TEST_AUDIT_PATH

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from src.cortexiq.app import app  # noqa: E402

client = TestClient(app)


@pytest.fixture(autouse=True)
def _clean_audit_log():
    Path(_TEST_AUDIT_PATH).unlink(missing_ok=True)
    yield
    Path(_TEST_AUDIT_PATH).unlink(missing_ok=True)


def _ingest(domain, filename, content, as_group):
    return client.post(
        "/ingest",
        data={"domain": domain},
        files={"files": (filename, content, "text/markdown")},
        headers={"X-User-Id": f"{as_group}-uploader", "X-User-Groups": as_group},
    )


def test_ingest_reports_and_strips_pii():
    resp = _ingest("engineering", "contact.md", b"Reach the on-call at ops@ferfier.example any time.", "eng-team")
    assert resp.status_code == 200
    assert resp.json()["ingested"][0]["chunks_with_pii_redacted"] == 1

    # Ask about it through the offline template provider (echoes retrieved
    # context back) — the raw email must never appear in what comes back.
    resp = client.post(
        "/chat",
        json={"question": "who do I contact on call", "domain": "engineering"},
        headers={"X-User-Id": "eng-user", "X-User-Groups": "eng-team"},
    )
    assert resp.status_code == 200
    assert "ops@ferfier.example" not in resp.text
    assert "REDACTED:EMAIL" in resp.text


def test_chat_writes_an_audit_entry():
    _ingest("engineering", "batching.md", b"Continuous batching improves throughput.", "eng-team")
    client.post(
        "/chat",
        json={"question": "what improves throughput", "domain": "engineering"},
        headers={"X-User-Id": "eng-user", "X-User-Groups": "eng-team"},
    )

    lines = Path(_TEST_AUDIT_PATH).read_text().strip().splitlines()
    assert len(lines) >= 1
    entry = json.loads(lines[-1])
    assert entry["subject"] == "eng-user"
    assert entry["question"] == "what improves throughput"
    assert entry["egress"]["tier"] == "private"
    assert entry["egress"]["allowed"] is True


def test_audit_endpoint_gated_to_leadership():
    resp = client.get("/audit", headers={"X-User-Id": "eng-user", "X-User-Groups": "eng-team"})
    assert resp.status_code == 403

    resp = client.get("/audit", headers={"X-User-Id": "exec", "X-User-Groups": "leadership"})
    assert resp.status_code == 200
    assert "entries" in resp.json()
