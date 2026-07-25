"""Unit tests for RAG core hardening: BM25, reciprocal rank fusion, the
lexical reranker, hybrid retrieval, and citation building — all pure Python,
no network or heavy ML deps."""
from src.cortexiq.models import Chunk, Retrieved
from src.cortexiq.providers import HashedEmbedder, InMemoryCosineVectorStore
from src.cortexiq.rag import (
    BM25Index,
    LexicalOverlapReranker,
    build_citations,
    hybrid_retrieve,
    reciprocal_rank_fusion,
)


def _chunk(id_, text, domain="eng", source="doc.md", acl=None):
    return Chunk(id=id_, text=text, domain=domain, source=source, acl=acl or ["all"])


def test_bm25_finds_exact_keyword_match_even_with_weak_dense_signal():
    index = BM25Index()
    chunks = [
        _chunk("1", "Continuous batching improves GPU utilization during inference."),
        _chunk("2", "The quarterly offsite is scheduled for next month."),
    ]
    index.add(chunks)
    results = index.search("continuous batching GPU", domain="eng", top_k=5)
    assert results
    assert results[0].chunk.id == "1"


def test_bm25_is_domain_isolated():
    index = BM25Index()
    index.add([_chunk("1", "budget figures for finance", domain="finance")])
    assert index.search("budget figures", domain="eng", top_k=5) == []
    assert index.search("budget figures", domain="finance", top_k=5)


def test_reciprocal_rank_fusion_favors_items_ranked_high_in_both_lists():
    a = _chunk("a", "vLLM continuous batching")
    b = _chunk("b", "unrelated onboarding doc")
    c = _chunk("c", "another unrelated doc")

    dense = [Retrieved(chunk=a, score=0.9), Retrieved(chunk=b, score=0.5)]
    keyword = [Retrieved(chunk=a, score=5.0), Retrieved(chunk=c, score=2.0)]

    fused = reciprocal_rank_fusion(dense, keyword)
    assert fused[0].chunk.id == "a"  # appears top-ranked in both lists
    assert {r.chunk.id for r in fused} == {"a", "b", "c"}


def test_lexical_reranker_prefers_higher_term_overlap():
    query = "continuous batching throughput"
    candidates = [
        Retrieved(chunk=_chunk("low", "the office has a new coffee machine"), score=0.0),
        Retrieved(chunk=_chunk("high", "continuous batching improves throughput significantly"), score=0.0),
    ]
    ranked = LexicalOverlapReranker().rerank(query, candidates, top_k=2)
    assert ranked[0].chunk.id == "high"


def test_lexical_reranker_ignores_stopwords_when_scoring():
    # Regression test: before stopwords were excluded, a fully off-topic
    # query could outscore a genuinely relevant one purely because it
    # happened to share more generic words ("is", "the", "for", "what")
    # with a chunk — which is exactly what let an irrelevant answer get
    # served instead of "no relevant results."
    off_topic_query = "what is the weather forecast for tomorrow"
    on_topic_query = "what memory technique does vLLM use for the KV cache"
    chunk = _chunk("c", "vLLM introduces PagedAttention, a memory management technique for the KV cache.")
    candidates = [Retrieved(chunk=chunk, score=0.0)]

    off_topic_score = LexicalOverlapReranker().rerank(off_topic_query, candidates, top_k=1)[0].score
    on_topic_score = LexicalOverlapReranker().rerank(on_topic_query, candidates, top_k=1)[0].score

    assert off_topic_score == 0.0
    assert on_topic_score > off_topic_score


def test_lexical_reranker_default_min_relevance_is_conservative():
    assert LexicalOverlapReranker().default_min_relevance == 0.2


def test_hybrid_retrieve_end_to_end_pure_python():
    embedder = HashedEmbedder(dims=32)
    store = InMemoryCosineVectorStore()
    bm25 = BM25Index()
    reranker = LexicalOverlapReranker()

    texts = [
        "Continuous batching improves GPU utilization during inference serving.",
        "New hires get a laptop during week one of onboarding.",
    ]
    chunks = [
        Chunk(id=str(i), text=t, domain="eng", source="doc.md", acl=["eng-team"], embedding=embedder.embed([t])[0])
        for i, t in enumerate(texts)
    ]
    store.upsert(chunks)
    bm25.add(chunks)

    query_embedding = embedder.embed(["what improves GPU utilization"])[0]
    results = hybrid_retrieve(
        "what improves GPU utilization",
        query_embedding,
        "eng",
        store,
        bm25,
        reranker,
        allowed_groups=["eng-team"],
        candidate_k=5,
    )
    assert results
    assert "batching" in results[0].chunk.text.lower()


def test_hybrid_retrieve_respects_acl():
    embedder = HashedEmbedder(dims=32)
    store = InMemoryCosineVectorStore()
    bm25 = BM25Index()
    reranker = LexicalOverlapReranker()

    text = "restricted board compensation figures"
    embedding = embedder.embed([text])[0]
    chunk = Chunk(id="1", text=text, domain="finance", source="s.md", acl=["finance-team"], embedding=embedding)
    store.upsert([chunk])
    bm25.add([chunk])

    query_embedding = embedder.embed(["board compensation figures"])[0]
    results = hybrid_retrieve(
        "board compensation figures",
        query_embedding,
        "finance",
        store,
        bm25,
        reranker,
        allowed_groups=["eng-team"],
    )
    assert results == []


def test_build_citations_dedups_and_carries_deep_link():
    chunk = Chunk(id="1", text="x", domain="eng", source="doc.md", metadata={"deep_link": "/domains/eng/x#1"})
    retrieved = [Retrieved(chunk=chunk, score=1.0), Retrieved(chunk=chunk, score=0.9)]
    citations = build_citations(retrieved)
    assert len(citations) == 1
    assert citations[0].deep_link == "/domains/eng/x#1"
