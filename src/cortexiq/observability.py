"""
Observability & control plane / ImpactAI (spec section 5.6): Prometheus
metrics for the RAG core and governance rail, a per-domain FinOps cost
estimator, and the feedback loop (thumbs up/down -> review queue).

Retrieval evals (recall@k, faithfulness) already run in CI (Phase 4,
evals.py) — that covers spec's "L5 RAG quality evals in CI" bullet. This
module is the runtime side: what happens while the app is live and serving
real traffic.
"""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from prometheus_client import Counter, Gauge, Histogram

# --------------------------------------------------------------------------
# Prometheus metrics
# --------------------------------------------------------------------------

TTFT = Histogram(
    "cortexiq_ttft_seconds",
    "Time to first token per chat request",
    buckets=[0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0],
)
TOKENS_PER_SECOND = Histogram(
    "cortexiq_tokens_per_second",
    "Token generation throughput per chat request",
    buckets=[5, 10, 25, 50, 100, 200, 500],
)
QUERY_LATENCY = Histogram(
    "cortexiq_query_latency_seconds",
    "End-to-end /chat latency (retrieval + generation)",
    buckets=[0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0],
)
EMBED_SECONDS = Histogram(
    "cortexiq_embed_seconds",
    "Query embedding latency",
    buckets=[0.001, 0.01, 0.05, 0.1, 0.5],
)
CHUNKS_INDEXED = Gauge("cortexiq_chunks_indexed_total", "Chunks in the vector store, per domain", ["domain"])
CHAT_ERRORS = Counter("cortexiq_chat_errors_total", "Chat requests that raised during generation")
QUERIES_TOTAL = Counter("cortexiq_queries_total", "Chat requests served, per domain queried", ["domain"])
EGRESS_DECISIONS = Counter("cortexiq_egress_decisions_total", "Egress gate decisions", ["tier", "allowed"])
FEEDBACK_TOTAL = Counter("cortexiq_feedback_total", "Feedback submissions, per rating", ["rating"])
ESTIMATED_COST_USD = Counter(
    "cortexiq_estimated_cost_usd_total", "Estimated inference spend, per domain (FinOps)", ["domain"]
)


@contextmanager
def timer(histogram: Histogram):
    start = time.perf_counter()
    yield
    histogram.observe(time.perf_counter() - start)


def record_egress(tier: str, allowed: bool) -> None:
    EGRESS_DECISIONS.labels(tier=tier, allowed=str(allowed).lower()).inc()


# --------------------------------------------------------------------------
# FinOps — per-domain cost attribution (spec 5.6)
# --------------------------------------------------------------------------

# Illustrative $/1K tokens by inference provider class name. Swap for real
# billed rates in production — demo-grade estimate, not finance-grade.
COST_PER_1K_TOKENS = {
    "TemplateInferenceProvider": 0.0,
    "VLLMInferenceProvider": 0.0,  # self-hosted — a compute cost, not per-token
    "GroqInferenceProvider": 0.05,
    "AzureOpenAIInferenceProvider": 0.50,
    "BedrockInferenceProvider": 0.50,
    "VertexInferenceProvider": 0.50,
}


def estimate_cost_usd(provider_name: str, token_count: int) -> float:
    rate = COST_PER_1K_TOKENS.get(provider_name, 0.0)
    return (token_count / 1000.0) * rate


class FinOpsTracker:
    """In-memory per-domain usage counters, dual-written alongside the
    Prometheus counters above — Prometheus is for Grafana/alerting;
    this is what GET /finops reads back for a human-readable chargeback/
    showback report without reaching into prometheus_client's internals.
    Process-local — a multi-replica deployment would back this with a real
    aggregation store (or just read Prometheus directly); fine at demo scale."""

    def __init__(self):
        self._by_domain: dict[str, dict] = defaultdict(lambda: {"queries": 0, "estimated_cost_usd": 0.0})

    def record(self, domain: str, provider_name: str, token_count: int) -> None:
        cost = estimate_cost_usd(provider_name, token_count)
        entry = self._by_domain[domain]
        entry["queries"] += 1
        entry["estimated_cost_usd"] = round(entry["estimated_cost_usd"] + cost, 6)

    def summary(self) -> list[dict]:
        return [{"domain": d, **v} for d, v in sorted(self._by_domain.items())]


_finops = FinOpsTracker()


def record_query(domains: list[str], provider_name: str, token_count: int) -> None:
    """Attributes the full query count + estimated cost to every domain that
    contributed at least one chunk to the final answer — a simplification:
    real chargeback would pro-rate by retrieved-chunk or token share per
    domain. Good enough for per-department visibility, not for a finance
    reconciliation."""
    for domain in domains:
        QUERIES_TOTAL.labels(domain=domain).inc()
        cost = estimate_cost_usd(provider_name, token_count)
        if cost:
            ESTIMATED_COST_USD.labels(domain=domain).inc(cost)
        _finops.record(domain, provider_name, token_count)


def finops_summary() -> list[dict]:
    return _finops.summary()


# --------------------------------------------------------------------------
# Feedback loop — thumbs up/down -> review queue (spec 5.6)
# --------------------------------------------------------------------------


def _feedback_path() -> Path:
    path = Path(os.environ.get("FEEDBACK_LOG_PATH", "./data/feedback/feedback.log"))
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def record_feedback(subject: str, domain: str, question: str, rating: str, comment: str | None = None) -> dict:
    if rating not in ("up", "down"):
        raise ValueError("rating must be 'up' or 'down'")
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "subject": subject,
        "domain": domain,
        "question": question,
        "rating": rating,
        "comment": comment,
    }
    with open(_feedback_path(), "a") as f:
        f.write(json.dumps(entry) + "\n")
    FEEDBACK_TOTAL.labels(rating=rating).inc()
    return entry


def read_feedback(limit: int = 50, rating: str | None = None) -> list[dict]:
    path = _feedback_path()
    if not path.exists():
        return []
    entries = [json.loads(line) for line in path.read_text().strip().splitlines() if line]
    if rating:
        entries = [e for e in entries if e["rating"] == rating]
    return entries[-limit:]
