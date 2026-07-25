"""
Integration tests — observability & control plane (Phase 5) exercised
through the real HTTP app: /metrics exposes our custom series, /feedback
round-trips and is gated on read, /finops reports per-domain spend, and a
failing inference provider actually increments cortexiq_chat_errors_total
instead of just dropping the connection.
"""
import os

os.environ.setdefault("EMBEDDER_PROVIDER", "hashed")
os.environ.setdefault("VECTOR_STORE_PROVIDER", "in-memory")
os.environ.setdefault("INFERENCE_PROVIDER", "template")
os.environ.setdefault("IDENTITY_PROVIDER", "header")
os.environ.setdefault("FEEDBACK_LOG_PATH", "./data/feedback/test_feedback.log")

from fastapi.testclient import TestClient

from src.cortexiq import app as app_module
from src.cortexiq.providers import InferenceProvider

client = TestClient(app_module.app)


def _ingest(domain, filename, content, as_group):
    return client.post(
        "/ingest",
        data={"domain": domain},
        files={"files": (filename, content, "text/markdown")},
        headers={"X-User-Id": f"{as_group}-uploader", "X-User-Groups": as_group},
    )


def test_metrics_endpoint_exposes_custom_series():
    _ingest("engineering", "obs.md", b"Continuous batching improves throughput.", "eng-team")
    client.post(
        "/chat",
        json={"question": "what improves throughput", "domain": "engineering"},
        headers={"X-User-Id": "eng-user", "X-User-Groups": "eng-team"},
    )
    resp = client.get("/metrics")
    assert resp.status_code == 200
    body = resp.text
    for series in (
        "cortexiq_ttft_seconds",
        "cortexiq_query_latency_seconds",
        "cortexiq_embed_seconds",
        "cortexiq_chunks_indexed_total",
        "cortexiq_queries_total",
        "cortexiq_egress_decisions_total",
    ):
        assert series in body, f"{series} missing from /metrics"


def test_feedback_round_trip_and_gating():
    resp = client.post(
        "/feedback",
        json={"question": "was this helpful", "domain": "engineering", "rating": "up", "comment": "nice"},
        headers={"X-User-Id": "eng-user", "X-User-Groups": "eng-team"},
    )
    assert resp.status_code == 200
    assert resp.json()["rating"] == "up"

    # eng-team can submit but not read the queue back
    resp = client.get("/feedback", headers={"X-User-Id": "eng-user", "X-User-Groups": "eng-team"})
    assert resp.status_code == 403

    resp = client.get("/feedback", headers={"X-User-Id": "exec", "X-User-Groups": "leadership"})
    assert resp.status_code == 200
    assert any(e["comment"] == "nice" for e in resp.json()["entries"])


def test_feedback_rejects_invalid_rating():
    resp = client.post(
        "/feedback",
        json={"question": "x", "rating": "sideways"},
        headers={"X-User-Id": "eng-user", "X-User-Groups": "eng-team"},
    )
    assert resp.status_code == 400


def test_finops_report_gated_and_shaped():
    _ingest("engineering", "finops.md", b"vLLM introduces PagedAttention for KV cache memory.", "eng-team")
    client.post(
        "/chat",
        json={"question": "PagedAttention KV cache", "domain": "engineering"},
        headers={"X-User-Id": "eng-user", "X-User-Groups": "eng-team"},
    )

    resp = client.get("/finops", headers={"X-User-Id": "eng-user", "X-User-Groups": "eng-team"})
    assert resp.status_code == 403

    resp = client.get("/finops", headers={"X-User-Id": "exec", "X-User-Groups": "leadership"})
    assert resp.status_code == 200
    domains = {row["domain"]: row for row in resp.json()["domains"]}
    assert "engineering" in domains
    assert domains["engineering"]["queries"] >= 1


class _FailingProvider(InferenceProvider):
    tier = "private"

    async def stream(self, messages, max_tokens=1024):
        raise RuntimeError("simulated provider failure")
        yield  # pragma: no cover — unreachable, satisfies the generator shape


def test_chat_error_is_reported_not_silently_dropped(monkeypatch):
    _ingest("engineering", "err.md", b"Continuous batching content for error test.", "eng-team")
    monkeypatch.setattr(app_module, "get_inference_provider", lambda: _FailingProvider())

    resp = client.post(
        "/chat",
        json={"question": "continuous batching content", "domain": "engineering"},
        headers={"X-User-Id": "eng-user", "X-User-Groups": "eng-team"},
    )
    assert resp.status_code == 200  # SSE stream already started — error is an event, not an HTTP failure
    assert "simulated provider failure" in resp.text

    # Counter is a process-global singleton shared across the whole test
    # session, so assert it's positive (this test bumped it), not an exact
    # value — other tests in the suite don't trigger errors today, but
    # pinning to "1" would make this fragile to execution order regardless.
    metrics = client.get("/metrics").text
    line = next(line for line in metrics.splitlines() if line.startswith("cortexiq_chat_errors_total"))
    assert float(line.split()[-1]) >= 1.0
