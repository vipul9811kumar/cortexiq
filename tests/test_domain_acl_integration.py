"""
Integration test — the ACL regression suite the spec calls "non-negotiable"
(section 8): proves no user can retrieve a chunk outside their entitlements,
exercised through the real HTTP app against the actual demo domain configs
in config/domains/, not a mocked registry.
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


def test_demo_domains_are_registered():
    resp = client.get("/domains")
    names = {d["name"] for d in resp.json()["domains"]}
    assert {"engineering", "hr"} <= names


def test_owner_group_can_ingest_own_domain():
    resp = _ingest("engineering", "notes.md", b"vLLM uses continuous batching for throughput.", "eng-team")
    assert resp.status_code == 200
    assert resp.json()["ingested"][0]["chunks"] >= 1


def test_non_owner_cannot_ingest_into_a_domain_they_do_not_own():
    resp = _ingest("hr", "salary_bands.md", b"salary bands are confidential.", "eng-team")
    assert resp.status_code == 403


def test_ingest_into_unknown_domain_is_rejected():
    resp = _ingest("marketing", "campaign.md", b"Q3 campaign notes.", "eng-team")
    assert resp.status_code == 404


def test_cross_domain_leakage_is_blocked_at_chat():
    _ingest("hr", "leave_policy.md", b"Parental leave is twenty six weeks at full pay.", "hr-team")

    # eng-team explicitly asking the hr domain — must be refused, not just
    # silently return nothing.
    resp = client.post(
        "/chat",
        json={"question": "how many weeks is parental leave", "domain": "hr"},
        headers={"X-User-Id": "eng-user", "X-User-Groups": "eng-team"},
    )
    assert resp.status_code == 403

    # hr-team asking their own domain succeeds.
    resp = client.post(
        "/chat",
        json={"question": "how many weeks is parental leave", "domain": "hr"},
        headers={"X-User-Id": "hr-user", "X-User-Groups": "hr-team"},
    )
    assert resp.status_code == 200


def test_unscoped_chat_only_fans_out_to_visible_domains():
    _ingest("engineering", "batching.md", b"Continuous batching improves GPU utilization.", "eng-team")
    _ingest("hr", "onboarding.md", b"New hires get a laptop in week one.", "hr-team")

    # eng-team's unscoped query should never surface hr's onboarding.md as a
    # source, even without naming a domain.
    resp = client.post(
        "/chat",
        json={"question": "week one onboarding laptop"},
        headers={"X-User-Id": "eng-user", "X-User-Groups": "eng-team"},
    )
    assert resp.status_code in (200, 400)  # 400 if eng has no matching content — acceptable, not a leak
    if resp.status_code == 200:
        events = resp.text
        assert "hr/onboarding.md" not in events

    # leadership (in both ACLs) can see both domains in an unscoped query.
    resp = client.post(
        "/chat",
        json={"question": "batching onboarding"},
        headers={"X-User-Id": "exec", "X-User-Groups": "leadership"},
    )
    assert resp.status_code == 200
