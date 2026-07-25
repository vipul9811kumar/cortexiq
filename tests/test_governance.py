"""Unit tests for the governance rail: PII redaction and the egress/DLP gate,
independent of the HTTP layer."""
from src.cortexiq.governance import egress_gate, redact_pii
from src.cortexiq.models import Chunk


def test_redact_pii_finds_and_masks_email():
    redacted, found = redact_pii("Contact ops@ferfier.example for access.")
    assert "email" in found
    assert "ops@ferfier.example" not in redacted
    assert "[REDACTED:EMAIL]" in redacted


def test_redact_pii_finds_ssn():
    redacted, found = redact_pii("SSN on file: 123-45-6789.")
    assert "ssn" in found
    assert "123-45-6789" not in redacted


def test_redact_pii_no_false_positive_on_clean_text():
    redacted, found = redact_pii("vLLM uses continuous batching for throughput.")
    assert found == []
    assert redacted == "vLLM uses continuous batching for throughput."


def _chunk(sensitivity: str) -> Chunk:
    return Chunk(id="1", text="x", domain="eng", source="s.md", sensitivity=sensitivity)


def test_private_tier_passes_through_untouched_even_with_pii():
    context = "Contact ops@ferfier.example for access."
    gated, decision = egress_gate(context, [_chunk("internal")], tier="private")
    assert decision.allowed is True
    assert gated == context  # untouched — nothing leaves the perimeter, no need to redact
    assert decision.redactions_applied == []


def test_public_tier_redacts_pii_on_internal_and_confidential():
    context = "Contact ops@ferfier.example for access."
    gated, decision = egress_gate(context, [_chunk("confidential")], tier="public")
    assert decision.allowed is True
    assert "ops@ferfier.example" not in gated
    assert "email" in decision.redactions_applied


def test_public_tier_blocks_restricted_sensitivity_outright():
    gated, decision = egress_gate("board salary figures", [_chunk("restricted")], tier="public")
    assert decision.allowed is False
    assert gated == ""
    assert "restricted" in decision.reason
