"""
RAG quality evals (spec section 8, L5): recall@k against a small labelled
set, and a faithfulness check that an answer doesn't contain claims absent
from the retrieved context.

faithfulness_heuristic() is deterministic and offline (token overlap) —
that's deliberate: CI must gate merges without needing a funded API key
(spec 8: "gate merges on thresholds"). llm_judge_faithfulness() is the real
production quality bar, reusing whatever InferenceProvider is configured;
it's provided and tested for its wiring, but isn't part of the CI gate.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .rag import _content_words


@dataclass
class EvalCase:
    question: str
    domain: str
    expected_source: str


def recall_at_k(results: list[tuple[EvalCase, list[str]]]) -> float:
    """results: (eval_case, sources_returned_for_that_question) pairs.
    Fraction of cases where the expected source appears anywhere in the
    returned sources (i.e. within whatever top_k the caller queried with)."""
    if not results:
        return 0.0
    hits = sum(1 for case, sources in results if any(case.expected_source in s for s in sources))
    return hits / len(results)


def faithfulness_heuristic(context: str, answer: str) -> float:
    """Fraction of the answer's content words that also appear in the
    retrieved context — a cheap, deterministic proxy for "is this grounded
    in what was retrieved," good enough to gate CI without an LLM call.
    A hallucinated claim introduces content words absent from the context,
    which this catches; it won't catch a fluent-but-wrong paraphrase using
    only in-context vocabulary — that's what llm_judge_faithfulness is for."""
    answer_words = _content_words(answer)
    if not answer_words:
        return 1.0
    context_words = _content_words(context)
    grounded = answer_words & context_words
    return len(grounded) / len(answer_words)


async def llm_judge_faithfulness(question: str, context: str, answer: str, inference_provider) -> float:
    """Real LLM-as-judge — asks the configured inference provider whether
    the answer is fully supported by the context, on a 0-10 scale normalized
    to 0-1. Production quality path; deliberately not used in the CI gate
    (requires a real, funded provider, and LLM judges aren't perfectly
    deterministic run to run)."""
    prompt = [
        {"role": "system", "content": "You are a strict fact-checker. Reply with only a number from 0 to 10."},
        {
            "role": "user",
            "content": (
                f"Context:\n{context}\n\nQuestion: {question}\nAnswer: {answer}\n\n"
                "On a scale of 0-10, how fully is this answer supported by the context alone? "
                "Reply with only the number."
            ),
        },
    ]
    text = "".join([tok async for tok in inference_provider.stream(prompt, max_tokens=8)])
    match = re.search(r"\d+", text)
    return (int(match.group()) / 10.0) if match else 0.0
