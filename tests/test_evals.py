"""
Quality & eval framework (spec section 8, L5).

- faithfulness_heuristic is unit-tested directly with constructed grounded
  vs. hallucinated answers, to prove the scorer actually discriminates.
- llm_judge_faithfulness's wiring is tested against a fake InferenceProvider
  (no network/API key needed) — proves the parsing is correct; not run
  against a real model in CI.
- recall@k is measured for real: the two demo docs are ingested through the
  actual HTTP app and every question in config/eval/qa_set.yaml is asked
  through the actual hybrid-retrieve pipeline. This is the piece that gates
  merges — spec 8: "gate merges on thresholds."
"""
import asyncio
import json
import os
from pathlib import Path

os.environ.setdefault("EMBEDDER_PROVIDER", "hashed")
os.environ.setdefault("VECTOR_STORE_PROVIDER", "in-memory")
os.environ.setdefault("INFERENCE_PROVIDER", "template")
os.environ.setdefault("IDENTITY_PROVIDER", "header")

import yaml
from fastapi.testclient import TestClient

from src.cortexiq.app import app
from src.cortexiq.evals import EvalCase, faithfulness_heuristic, llm_judge_faithfulness, recall_at_k

client = TestClient(app)

# Recall@k below this fails CI. Calibrated against the hashed-embedder +
# BM25 offline path — a real embedding model (sentence-transformers) should
# only do better, never worse, so this threshold is a conservative floor.
RECALL_THRESHOLD = 0.7


# --------------------------------------------------------------------------
# faithfulness_heuristic — pure unit tests, no app/network involved
# --------------------------------------------------------------------------


def test_faithfulness_heuristic_scores_grounded_answer_high():
    context = "Continuous batching improves GPU utilization by slotting new requests in immediately."
    answer = "Continuous batching improves GPU utilization."
    assert faithfulness_heuristic(context, answer) == 1.0


def test_faithfulness_heuristic_scores_hallucinated_claim_low():
    context = "Continuous batching improves GPU utilization by slotting new requests in immediately."
    answer = "The company's Q3 revenue grew forty percent due to new enterprise contracts."
    score = faithfulness_heuristic(context, answer)
    assert score < 0.3


def test_faithfulness_heuristic_empty_answer_is_vacuously_faithful():
    assert faithfulness_heuristic("some context", "") == 1.0


# --------------------------------------------------------------------------
# llm_judge_faithfulness — wiring test with a fake provider, no API key
# --------------------------------------------------------------------------


class _FakeJudgeProvider:
    def __init__(self, reply: str):
        self._reply = reply

    async def stream(self, messages, max_tokens=8):
        yield self._reply


def test_llm_judge_faithfulness_parses_numeric_reply():
    score = asyncio.run(llm_judge_faithfulness("q", "context", "answer", _FakeJudgeProvider("8")))
    assert score == 0.8


def test_llm_judge_faithfulness_defaults_to_zero_on_unparseable_reply():
    score = asyncio.run(llm_judge_faithfulness("q", "context", "answer", _FakeJudgeProvider("not a number")))
    assert score == 0.0


# --------------------------------------------------------------------------
# recall@k — real, through the actual HTTP app and hybrid retrieval path
# --------------------------------------------------------------------------


def _load_eval_cases() -> list[EvalCase]:
    path = Path(__file__).parent.parent / "config" / "eval" / "qa_set.yaml"
    raw = yaml.safe_load(path.read_text())
    return [EvalCase(**case) for case in raw]


def _ingest_demo_docs():
    docs_dir = Path(__file__).parent.parent / "docs"
    for filename in ("inference_concepts.md", "vllm_overview.md"):
        content = (docs_dir / filename).read_bytes()
        resp = client.post(
            "/ingest",
            data={"domain": "engineering"},
            files={"files": (filename, content, "text/markdown")},
            headers={"X-User-Id": "eval-runner", "X-User-Groups": "eng-team"},
        )
        assert resp.status_code == 200, resp.text


def test_recall_at_k_gate():
    _ingest_demo_docs()
    cases = _load_eval_cases()

    results = []
    for case in cases:
        resp = client.post(
            "/chat",
            json={"question": case.question, "domain": case.domain, "top_k": 4},
            headers={"X-User-Id": "eval-runner", "X-User-Groups": "eng-team"},
        )
        assert resp.status_code == 200, f"{case.question!r} -> HTTP {resp.status_code}: {resp.text}"
        preamble = json.loads(resp.text.splitlines()[0][len("data: ") :])
        results.append((case, preamble["sources"]))

    score = recall_at_k(results)
    misses = [case.question for case, sources in results if not any(case.expected_source in s for s in sources)]
    assert score >= RECALL_THRESHOLD, f"recall@k={score:.2f} below {RECALL_THRESHOLD}; missed: {misses}"
