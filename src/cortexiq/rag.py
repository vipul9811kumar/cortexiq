"""
RAG core (spec section 5.3): hybrid retrieval (dense vector + BM25 keyword,
reciprocal-rank fused), a reranker on the fused candidate set, and citation
building. Domain fan-out and ACL enforcement live in app.py; this module is
what happens once the caller already knows which domain to search.

The reranker follows the same "local zero-dep vs real ML" pattern as the
provider seam (Phase 0) — spec section 4 only names four provider
interfaces, and reranking isn't cloud-swappable in that sense, so it's kept
here rather than in providers.py, but the shape (ABC + env-var factory) is
deliberately identical for consistency.

Known scope cut: BM25Index is in-process and unpersisted. A restart against
a persistent VectorStore (Chroma/pgvector/Qdrant) loses the keyword index
until re-ingested — the dense path still works, hybrid degrades to
vector-only until then. Production hardening: persist the BM25 postings or
rebuild it from the vector store on startup.
"""
from __future__ import annotations

import math
import os
import re
from abc import ABC, abstractmethod
from collections import Counter, defaultdict

from .models import Chunk, Citation, Retrieved


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


# Used only by LexicalOverlapReranker's overlap fraction, not by BM25 (BM25's
# IDF weighting already naturally down-weights common terms — that's what
# IDF *is*). Without this filter, generic words ("is", "the", "for", "what")
# trivially inflate overlap against any reasonably-sized chunk regardless of
# topic, which showed up as a real bug: an off-topic query could outscore a
# genuinely relevant one because it happened to share more stopwords.
_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on", "for", "and", "or",
    "it", "this", "that", "with", "by", "as", "be", "at", "from", "each", "its", "how", "what",
    "does", "do", "you", "your", "i", "we",
}


def _content_words(text: str) -> set[str]:
    return {t for t in _tokenize(text) if t not in _STOPWORDS and len(t) > 2}


def _acl_allows(chunk: Chunk, allowed_groups: list[str] | None) -> bool:
    if allowed_groups is None:
        return True
    return "all" in chunk.acl or bool(set(chunk.acl) & set(allowed_groups))


# --------------------------------------------------------------------------
# BM25 keyword index — per domain, maintained alongside whatever VectorStore
# is selected. Pure Python, stdlib only.
# --------------------------------------------------------------------------


class BM25Index:
    """Okapi BM25 over an in-process, per-domain postings list. Fine at
    demo/departmental scale; a production connector SDK ingesting at real
    volume would want this behind a real search engine (OpenSearch/
    Elasticsearch) — the fusion step downstream doesn't care which BM25
    implementation produced the ranking."""

    K1 = 1.5
    B = 0.75

    def __init__(self):
        self._chunks: dict[str, list[Chunk]] = defaultdict(list)
        self._term_freqs: dict[str, list[Counter]] = defaultdict(list)
        self._doc_lens: dict[str, list[int]] = defaultdict(list)
        self._doc_freqs: dict[str, Counter] = defaultdict(Counter)

    def add(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            tokens = _tokenize(chunk.text)
            domain = chunk.domain
            freqs = Counter(tokens)
            self._chunks[domain].append(chunk)
            self._term_freqs[domain].append(freqs)
            self._doc_lens[domain].append(len(tokens))
            for term in freqs:
                self._doc_freqs[domain][term] += 1

    def search(self, query: str, domain: str, top_k: int) -> list[Retrieved]:
        chunks = self._chunks.get(domain, [])
        if not chunks:
            return []
        query_terms = _tokenize(query)
        n = len(chunks)
        avgdl = (sum(self._doc_lens[domain]) / n) if n else 0.0
        scored = []
        for i, chunk in enumerate(chunks):
            freqs = self._term_freqs[domain][i]
            dl = self._doc_lens[domain][i]
            score = 0.0
            for term in query_terms:
                f = freqs.get(term, 0)
                if f == 0:
                    continue
                df = self._doc_freqs[domain][term]
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                denom = f + self.K1 * (1 - self.B + self.B * dl / (avgdl or 1))
                score += idf * (f * (self.K1 + 1)) / denom
            if score > 0:
                scored.append((score, chunk))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [Retrieved(chunk=c, score=s) for s, c in scored[:top_k]]


def reciprocal_rank_fusion(*ranked_lists: list[Retrieved], k: int = 60) -> list[Retrieved]:
    """Merges independently-ranked result lists (e.g. dense vector + BM25
    keyword) without needing their scores on comparable scales — standard
    RRF: score(chunk) = sum(1 / (k + rank)) across every list it appears in.
    Fusion key is (domain, source, text) rather than chunk.id, since some
    VectorStore.search implementations don't reliably round-trip ids."""
    fused: dict[tuple, float] = defaultdict(float)
    chunk_by_key: dict[tuple, Chunk] = {}
    for results in ranked_lists:
        for rank, r in enumerate(results):
            key = (r.chunk.domain, r.chunk.source, r.chunk.text)
            fused[key] += 1.0 / (k + rank + 1)
            chunk_by_key[key] = r.chunk
    ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
    return [Retrieved(chunk=chunk_by_key[key], score=score) for key, score in ranked]


# --------------------------------------------------------------------------
# Reranker — precision pass over the fused candidate set
# --------------------------------------------------------------------------


class Reranker(ABC):
    #: Score below which the top result should be treated as "no relevant
    #: match" rather than forced into an answer (app.py's /chat uses this).
    #: Each reranker's score scale is different — a lexical overlap fraction
    #: (0-1) and a cross-encoder logit (unbounded) aren't comparable — so
    #: this is reranker-specific. MIN_RELEVANCE_SCORE env var overrides it
    #: regardless of which reranker is active.
    default_min_relevance: float = 0.0

    @abstractmethod
    def rerank(self, query: str, candidates: list[Retrieved], top_k: int) -> list[Retrieved]: ...


class LexicalOverlapReranker(Reranker):
    """Fully offline, zero-dependency reranker — content-word overlap
    (stopwords excluded) between the query and each candidate. Not as
    precise as a real cross-encoder, but keeps the whole pipeline runnable
    air-gapped and proves the rerank stage's wiring end to end."""

    # Calibrated against the demo corpus: genuine matches score >= 0.25,
    # off-topic queries score 0.0 once stopwords are excluded from the
    # overlap calculation. 0.2 leaves margin on both sides.
    default_min_relevance = 0.2

    def rerank(self, query, candidates, top_k):
        query_terms = _content_words(query)
        scored = []
        for r in candidates:
            chunk_terms = _content_words(r.chunk.text)
            overlap = len(query_terms & chunk_terms) / (len(query_terms) or 1)
            scored.append(Retrieved(chunk=r.chunk, score=overlap))
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]


class CrossEncoderReranker(Reranker):
    """Real reranker quality — bge-reranker-base via sentence-transformers'
    CrossEncoder. Requires network access to download the model on first use."""

    # bge-reranker-base outputs an unbounded logit; roughly, positive means
    # "relevant." Treat this as a starting point, not a calibrated value —
    # tune via the MIN_RELEVANCE_SCORE env var against your real corpus.
    default_min_relevance = 0.0

    def __init__(self, model_name: str | None = None):
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model_name or os.environ.get("RERANKER_MODEL", "BAAI/bge-reranker-base"))

    def rerank(self, query, candidates, top_k):
        if not candidates:
            return []
        pairs = [(query, r.chunk.text) for r in candidates]
        scores = self._model.predict(pairs)
        scored = [Retrieved(chunk=r.chunk, score=float(s)) for r, s in zip(candidates, scores)]
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]


def get_reranker() -> Reranker:
    name = os.environ.get("RERANKER_PROVIDER", "lexical")
    if name == "lexical":
        return LexicalOverlapReranker()
    if name == "cross-encoder":
        return CrossEncoderReranker()
    raise ValueError(f"Unknown RERANKER_PROVIDER '{name}'. Options: lexical, cross-encoder")


def min_relevance_score(reranker: Reranker) -> float:
    override = os.environ.get("MIN_RELEVANCE_SCORE")
    return float(override) if override is not None else reranker.default_min_relevance


# --------------------------------------------------------------------------
# Hybrid retrieval — one domain at a time; app.py fans this out across every
# domain visible to the caller and merges the results.
# --------------------------------------------------------------------------


def hybrid_retrieve(
    query: str,
    query_embedding: list[float],
    domain: str,
    vector_store,
    bm25_index: BM25Index,
    reranker: Reranker,
    allowed_groups: list[str] | None,
    candidate_k: int = 20,
) -> list[Retrieved]:
    """query_embedding is computed once by the caller and passed in — a
    multi-domain fan-out (app.py) would otherwise re-embed the identical
    query text once per domain. This also gives the caller a single clean
    place to measure embed latency (observability.py's EMBED_SECONDS)."""
    dense = vector_store.search(query_embedding, top_k=candidate_k, allowed_groups=allowed_groups, domain=domain)
    keyword_candidates = bm25_index.search(query, domain=domain, top_k=candidate_k)
    keyword = [r for r in keyword_candidates if _acl_allows(r.chunk, allowed_groups)]
    fused = reciprocal_rank_fusion(dense, keyword)
    return reranker.rerank(query, fused, top_k=candidate_k)


# --------------------------------------------------------------------------
# Citations — "no citation, no claim" (spec 5.3)
# --------------------------------------------------------------------------


def build_citations(retrieved: list[Retrieved]) -> list[Citation]:
    seen = set()
    citations = []
    for r in retrieved:
        key = (r.chunk.domain, r.chunk.source)
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            Citation(source=r.chunk.source, domain=r.chunk.domain, deep_link=r.chunk.metadata.get("deep_link"))
        )
    return citations
