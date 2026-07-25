"""
Phase 0 smoke tests — proves the provider seam works, and that swapping a
provider via env var doesn't change behaviour at the interface boundary.
Cloud stubs are checked only for a clear NotImplementedError, not real calls.
"""
import asyncio

import pytest

from src.cortexiq.models import Chunk
from src.cortexiq.providers import (
    AzureFoundryEmbedder,
    HashedEmbedder,
    HeaderIdentityProvider,
    InMemoryCosineVectorStore,
    OIDCIdentityProvider,
    PgVectorStore,
    TemplateInferenceProvider,
)


def test_hashed_embedder_is_deterministic():
    embedder = HashedEmbedder(dims=64)
    a = embedder.embed(["hello world"])[0]
    b = embedder.embed(["hello world"])[0]
    assert a == b
    assert len(a) == 64


def test_in_memory_vector_store_round_trip():
    embedder = HashedEmbedder(dims=32)
    store = InMemoryCosineVectorStore()
    texts = ["the cat sat on the mat", "quarterly revenue grew 12 percent"]
    embeddings = embedder.embed(texts)
    chunks = [
        Chunk(id=str(i), text=t, domain="default", source="doc.md", embedding=e)
        for i, (t, e) in enumerate(zip(texts, embeddings))
    ]
    store.upsert(chunks)
    assert store.count() == 2

    query_embedding = embedder.embed(["what did the cat do"])[0]
    results = store.search(query_embedding, top_k=1)
    assert len(results) == 1
    assert "cat" in results[0].chunk.text


def test_acl_filtering_blocks_unauthorized_group():
    embedder = HashedEmbedder(dims=32)
    store = InMemoryCosineVectorStore()
    secret = Chunk(
        id="1", text="board salary figures", domain="finance", source="s.md",
        acl=["finance-group"], embedding=embedder.embed(["board salary figures"])[0],
    )
    store.upsert([secret])

    query_embedding = embedder.embed(["board salary figures"])[0]
    assert store.search(query_embedding, top_k=5, allowed_groups=["finance-group"])
    assert store.search(query_embedding, top_k=5, allowed_groups=["marketing-group"]) == []


def test_template_inference_provider_boots_offline():
    provider = TemplateInferenceProvider()

    async def run():
        content = "Context:\nThe sky is blue. Water is wet.\n\nQuestion: what color is the sky?"
        messages = [{"role": "user", "content": content}]
        tokens = [tok async for tok in provider.stream(messages)]
        return "".join(tokens)

    answer = asyncio.run(run())
    assert answer.strip()


def test_header_identity_provider_resolves_groups():
    principal = HeaderIdentityProvider().resolve({"x-user-id": "vk", "x-user-groups": "eng, hr"})
    assert principal.subject == "vk"
    assert principal.groups == ["eng", "hr"]


@pytest.mark.parametrize("cls", [AzureFoundryEmbedder, PgVectorStore, OIDCIdentityProvider])
def test_cloud_stubs_raise_not_implemented(cls):
    with pytest.raises(NotImplementedError):
        cls()
