"""
Demo seed script — pre-loads the "engineering" and "hr" departments with
content so a live stakeholder walkthrough doesn't depend on a file upload
working on the first try. "legal" is deliberately left empty: its only
configured source is the Confluence connector stub, and showing that fail
cleanly (HTTP 501, actionable message) is itself a demo beat — see
docs/demo-runbook.md.

Run against an already-running app:

    make serve-enterprise            # terminal 1
    python scripts/seed_demo.py      # terminal 2

Safe to re-run — ingestion is idempotent (deterministic chunk IDs).
"""
import os
import sys
from pathlib import Path

import httpx

BASE_URL = os.environ.get("CORTEXIQ_URL", "http://localhost:8100")
ROOT = Path(__file__).resolve().parent.parent


def ingest(domain: str, filename: str, content: bytes, as_user: str, as_group: str) -> dict:
    resp = httpx.post(
        f"{BASE_URL}/ingest",
        data={"domain": domain},
        files={"files": (filename, content, "text/markdown")},
        headers={"X-User-Id": as_user, "X-User-Groups": as_group},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def main():
    try:
        health = httpx.get(f"{BASE_URL}/health", timeout=5).json()
    except httpx.ConnectError:
        print(f"Could not reach {BASE_URL} — start the app first (make serve-enterprise).", file=sys.stderr)
        sys.exit(1)
    print(f"Connected to {BASE_URL} — providers: {health['providers']}\n")

    for filename in ("inference_concepts.md", "vllm_overview.md"):
        content = (ROOT / "docs" / filename).read_bytes()
        result = ingest("engineering", filename, content, "alice", "eng-team")
        print(f"engineering/{filename}: {result['ingested']}")

    # Deliberately contains an email + phone number — this is what the PII
    # redaction demo beat points at if you don't want to live-upload one.
    hr_policy = (
        b"CortexIQ Employee Handbook Excerpt\n\n"
        b"Parental leave: employees are eligible for 26 weeks at full pay after 12 months of tenure.\n"
        b"Direct benefits questions to hr-benefits@ferfier.example or call 415-555-0199.\n"
        b"Salary bands are reviewed annually each March.\n"
    )
    result = ingest("hr", "employee_handbook.md", hr_policy, "bob", "hr-team")
    print(f"hr/employee_handbook.md: {result['ingested']}")

    print(
        "\nSeed complete. 'legal' intentionally left empty — its only source is the "
        "Confluence\nconnector stub; triggering POST /ingest/legal/sync live is the point of that beat."
    )


if __name__ == "__main__":
    main()
