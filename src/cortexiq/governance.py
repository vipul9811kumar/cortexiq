"""
Governance & security rail (spec section 5.5). Identity resolution and
retrieval-time ACL already live in providers.py / registry.py; this module is
the rest of it: PII redaction at ingest, a sensitivity-aware egress/DLP gate
before any context reaches a public-tier model, and an append-only audit log.

The audit log here is a JSONL file opened in append mode — good enough to
demo "immutable audit," but it is NOT actually tamper-proof (a local file can
be edited). Production hardening: write to storage with real WORM guarantees
(S3 Object Lock, or a DB role with INSERT-only grants) — the audit() call
signature below is the seam; only the sink underneath it needs to change.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from .models import Chunk, Principal

# --------------------------------------------------------------------------
# PII detection + redaction (ingest-time, spec 5.5)
# --------------------------------------------------------------------------

_PII_PATTERNS = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "phone": re.compile(r"\b(?:\+?\d{1,2}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
}


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Regex-based redaction — enough to demo the mechanism and its wiring.
    Swap for Presidio (or a cloud DLP API) in production for real coverage;
    this function is the seam, not the final implementation."""
    found: list[str] = []
    redacted = text
    for label, pattern in _PII_PATTERNS.items():
        if pattern.search(redacted):
            found.append(label)
            redacted = pattern.sub(f"[REDACTED:{label.upper()}]", redacted)
    return redacted, found


# --------------------------------------------------------------------------
# Egress / DLP gate (spec 5.4 + 5.5): private tier -> nothing leaves the
# perimeter; public tier -> redact PII, block 'restricted' outright, log the
# decision either way.
# --------------------------------------------------------------------------

SENSITIVITY_RANK = {"public": 0, "internal": 1, "confidential": 2, "restricted": 3}


@dataclass
class EgressDecision:
    allowed: bool
    tier: str
    reason: str
    redactions_applied: list[str]


def egress_gate(context: str, chunks: list[Chunk], tier: str) -> tuple[str, EgressDecision]:
    if tier == "private":
        return context, EgressDecision(
            allowed=True, tier=tier, reason="private tier — nothing leaves the perimeter", redactions_applied=[]
        )

    max_sensitivity = max((SENSITIVITY_RANK.get(c.sensitivity, 1) for c in chunks), default=0)
    if max_sensitivity >= SENSITIVITY_RANK["restricted"]:
        return "", EgressDecision(
            allowed=False,
            tier=tier,
            reason="context includes 'restricted' sensitivity chunks — public egress blocked",
            redactions_applied=[],
        )

    redacted_context, found = redact_pii(context)
    return redacted_context, EgressDecision(
        allowed=True, tier=tier, reason="public tier — PII redacted before egress", redactions_applied=found
    )


# --------------------------------------------------------------------------
# Immutable (append-only) audit log
# --------------------------------------------------------------------------


def _audit_path() -> Path:
    path = Path(os.environ.get("AUDIT_LOG_PATH", "./data/audit/audit.log"))
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def audit(
    principal: Principal,
    question: str,
    domains_queried: list[str],
    sources: list[str],
    egress: EgressDecision,
    inference_provider: str,
) -> dict:
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "subject": principal.subject,
        "groups": principal.groups,
        "question": question,
        "domains_queried": domains_queried,
        "sources": sources,
        "egress": asdict(egress),
        "inference_provider": inference_provider,
    }
    with open(_audit_path(), "a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def read_recent(limit: int = 50) -> list[dict]:
    path = _audit_path()
    if not path.exists():
        return []
    lines = path.read_text().strip().splitlines()
    return [json.loads(line) for line in lines[-limit:] if line]
