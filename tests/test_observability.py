"""Unit tests for the FinOps tracker and feedback loop storage, independent
of the HTTP layer (spec section 5.6)."""
from src.cortexiq.observability import FinOpsTracker, estimate_cost_usd, read_feedback, record_feedback


def test_estimate_cost_usd_zero_for_free_providers():
    assert estimate_cost_usd("TemplateInferenceProvider", 10_000) == 0.0
    assert estimate_cost_usd("VLLMInferenceProvider", 10_000) == 0.0


def test_estimate_cost_usd_scales_with_tokens():
    cost_1k = estimate_cost_usd("GroqInferenceProvider", 1000)
    cost_2k = estimate_cost_usd("GroqInferenceProvider", 2000)
    assert cost_2k == cost_1k * 2 > 0


def test_finops_tracker_accumulates_per_domain():
    tracker = FinOpsTracker()
    tracker.record("engineering", "GroqInferenceProvider", 1000)
    tracker.record("engineering", "GroqInferenceProvider", 1000)
    tracker.record("hr", "TemplateInferenceProvider", 500)

    summary = {row["domain"]: row for row in tracker.summary()}
    assert summary["engineering"]["queries"] == 2
    assert summary["engineering"]["estimated_cost_usd"] > 0
    assert summary["hr"]["queries"] == 1
    assert summary["hr"]["estimated_cost_usd"] == 0.0


def test_feedback_round_trips_and_filters_by_rating(tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBACK_LOG_PATH", str(tmp_path / "feedback.log"))
    record_feedback("alice", "engineering", "how does batching work", "up", comment="great answer")
    record_feedback("bob", "engineering", "what is AWQ", "down", comment=None)

    all_entries = read_feedback()
    assert len(all_entries) == 2

    up_only = read_feedback(rating="up")
    assert len(up_only) == 1
    assert up_only[0]["subject"] == "alice"
    assert up_only[0]["comment"] == "great answer"
