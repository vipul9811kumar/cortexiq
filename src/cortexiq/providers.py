"""
CortexIQ provider abstraction — the seam that makes the platform cloud-neutral
(spec section 4). Every external capability sits behind an interface here.
Nothing else in the codebase should import a cloud SDK or a specific vector
store directly — go through the factory functions at the bottom instead.

Selection is by environment variable, so swapping a provider is a config
change plus (at most) filling in one stub class — the request path,
governance, and observability layers stay untouched.
"""
from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

from .models import Chunk, Principal, Retrieved

# --------------------------------------------------------------------------
# Embedder — text -> vector
# --------------------------------------------------------------------------


class Embedder(ABC):
    @abstractmethod
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...

    @property
    @abstractmethod
    def dimensions(self) -> int: ...


class HashedEmbedder(Embedder):
    """Fully offline, zero-dependency embedder — hashed bag-of-words. No model
    download, no network call, ever. This is what lets the whole platform
    boot air-gapped; swap to SentenceTransformerEmbedder for real semantic
    retrieval quality in a demo with network access."""

    def __init__(self, dims: int = 256):
        self._dims = dims

    @property
    def dimensions(self) -> int:
        return self._dims

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        import hashlib
        import re

        vectors = []
        for text in texts:
            vec = [0.0] * self._dims
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                idx = int(hashlib.md5(token.encode()).hexdigest(), 16) % self._dims
                vec[idx] += 1.0
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class SentenceTransformerEmbedder(Embedder):
    """Local ML embedder — real semantic embeddings, CPU-only, no calls out
    once the model is cached. Default for demos with network access."""

    def __init__(self, model_name: str | None = None):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name or os.environ.get("EMBED_MODEL", "all-MiniLM-L6-v2"))

    @property
    def dimensions(self) -> int:
        return self._model.get_sentence_embedding_dimension()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return self._model.encode(list(texts)).tolist()


class AzureFoundryEmbedder(Embedder):
    """Production stub — Azure AI Foundry embeddings endpoint."""

    def __init__(self, *_, **__):
        raise NotImplementedError(
            "AzureFoundryEmbedder: set AZURE_FOUNDRY_ENDPOINT + AZURE_FOUNDRY_KEY and "
            "implement embed() via the azure-ai-inference SDK's EmbeddingsClient."
        )

    @property
    def dimensions(self) -> int: ...

    def embed(self, texts): ...


class BedrockTitanEmbedder(Embedder):
    """Production stub — AWS Bedrock Titan embeddings."""

    def __init__(self, *_, **__):
        raise NotImplementedError(
            "BedrockTitanEmbedder: requires a boto3 bedrock-runtime client and AWS "
            "credentials; implement embed() via InvokeModel against amazon.titan-embed-*."
        )

    @property
    def dimensions(self) -> int: ...

    def embed(self, texts): ...


class VertexEmbedder(Embedder):
    """Production stub — Google Vertex AI text embeddings."""

    def __init__(self, *_, **__):
        raise NotImplementedError(
            "VertexEmbedder: requires google-cloud-aiplatform and a GCP project; "
            "implement embed() via TextEmbeddingModel.get_embeddings()."
        )

    @property
    def dimensions(self) -> int: ...

    def embed(self, texts): ...


# --------------------------------------------------------------------------
# VectorStore — store + ACL-filtered search
# --------------------------------------------------------------------------


class VectorStore(ABC):
    @abstractmethod
    def upsert(self, chunks: Sequence[Chunk]) -> None: ...

    @abstractmethod
    def search(
        self,
        query_embedding: Sequence[float],
        top_k: int,
        allowed_groups: Sequence[str] | None = None,
        domain: str | None = None,
    ) -> list[Retrieved]:
        """allowed_groups=None means no ACL filtering (Phase 0 default, single
        implicit domain). Phase 1 populates real per-domain ACLs and this
        becomes the retrieval-time enforcement point (defence in depth —
        re-asserted again in governance.py before any chunk reaches a prompt)."""
        ...

    @abstractmethod
    def count(self, domain: str | None = None) -> int: ...


class InMemoryCosineVectorStore(VectorStore):
    """Fully offline, zero-dependency vector store — plain Python cosine
    similarity over an in-memory dict. Pairs with HashedEmbedder for a
    completely air-gapped demo path."""

    def __init__(self):
        self._chunks: dict[str, Chunk] = {}

    def upsert(self, chunks: Sequence[Chunk]) -> None:
        for chunk in chunks:
            self._chunks[chunk.id] = chunk

    def search(self, query_embedding, top_k, allowed_groups=None, domain=None):
        import math

        def cosine(a: Sequence[float], b: Sequence[float]) -> float:
            dot = sum(x * y for x, y in zip(a, b))
            na = math.sqrt(sum(x * x for x in a)) or 1.0
            nb = math.sqrt(sum(x * x for x in b)) or 1.0
            return dot / (na * nb)

        candidates = [
            c
            for c in self._chunks.values()
            if (domain is None or c.domain == domain)
            and (allowed_groups is None or "all" in c.acl or set(c.acl) & set(allowed_groups))
        ]
        scored = sorted(candidates, key=lambda c: cosine(query_embedding, c.embedding or []), reverse=True)
        return [Retrieved(chunk=c, score=cosine(query_embedding, c.embedding or [])) for c in scored[:top_k]]

    def count(self, domain: str | None = None) -> int:
        if domain is None:
            return len(self._chunks)
        return sum(1 for c in self._chunks.values() if c.domain == domain)


class ChromaVectorStore(VectorStore):
    """Local persistent store — ChromaDB. Chroma metadata values must be
    scalars, so ACL groups are stored as a comma-joined string and filtered
    in Python after retrieval; fine at demo scale, and the exact place
    pgvector/Qdrant's native filtered search replaces on the production
    swap."""

    def __init__(self, path: str | None = None, collection_name: str | None = None):
        import chromadb

        path = path or os.environ.get("CHROMA_PATH", "./data/chroma")
        name = collection_name or os.environ.get("CORTEXIQ_COLLECTION", "cortexiq_chunks")
        self._client = chromadb.PersistentClient(path=path)
        self._collection = self._client.get_or_create_collection(name)

    def upsert(self, chunks: Sequence[Chunk]) -> None:
        self._collection.upsert(
            ids=[c.id for c in chunks],
            embeddings=[c.embedding for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[
                {
                    "domain": c.domain,
                    "source": c.source,
                    "acl": ",".join(c.acl),
                    "sensitivity": c.sensitivity,
                }
                for c in chunks
            ],
        )

    def search(self, query_embedding, top_k, allowed_groups=None, domain=None):
        total = self._collection.count()
        if total == 0:
            return []
        n_candidates = min(max(top_k * 4, top_k), total)
        where = {"domain": domain} if domain else None
        results = self._collection.query(
            query_embeddings=[list(query_embedding)],
            n_results=n_candidates,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        retrieved: list[Retrieved] = []
        for doc, meta, dist in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        ):
            acl = (meta.get("acl") or "all").split(",")
            if allowed_groups is not None and "all" not in acl and not (set(acl) & set(allowed_groups)):
                continue
            chunk = Chunk(
                id="",
                text=doc,
                domain=meta.get("domain", "default"),
                source=meta.get("source", ""),
                acl=acl,
                sensitivity=meta.get("sensitivity", "internal"),
            )
            retrieved.append(Retrieved(chunk=chunk, score=1 - dist))
            if len(retrieved) >= top_k:
                break
        return retrieved

    def count(self, domain: str | None = None) -> int:
        if domain is None:
            return self._collection.count()
        return len(self._collection.get(where={"domain": domain})["ids"])


class PgVectorStore(VectorStore):
    """Production stub — Postgres + pgvector."""

    def __init__(self, *_, **__):
        raise NotImplementedError(
            "PgVectorStore: set PGVECTOR_DSN and implement upsert/search via "
            "psycopg + the vector extension (CREATE EXTENSION vector)."
        )

    def upsert(self, chunks): ...

    def search(self, query_embedding, top_k, allowed_groups=None, domain=None): ...

    def count(self, domain=None): ...


class QdrantVectorStore(VectorStore):
    """Production stub — Qdrant."""

    def __init__(self, *_, **__):
        raise NotImplementedError(
            "QdrantVectorStore: set QDRANT_URL (+ QDRANT_API_KEY) and implement "
            "upsert/search via qdrant-client, using payload filters for ACL/domain."
        )

    def upsert(self, chunks): ...

    def search(self, query_embedding, top_k, allowed_groups=None, domain=None): ...

    def count(self, domain=None): ...


class MilvusVectorStore(VectorStore):
    """Production stub — Milvus."""

    def __init__(self, *_, **__):
        raise NotImplementedError(
            "MilvusVectorStore: set MILVUS_URI and implement upsert/search via "
            "pymilvus, using scalar filtering expressions for ACL/domain."
        )

    def upsert(self, chunks): ...

    def search(self, query_embedding, top_k, allowed_groups=None, domain=None): ...

    def count(self, domain=None): ...


# --------------------------------------------------------------------------
# InferenceProvider — generate (private/public tier)
# --------------------------------------------------------------------------


class InferenceProvider(ABC):
    #: "private" -> nothing leaves the perimeter, egress_gate() is a no-op.
    #: "public" -> governance.egress_gate() must run before this provider
    #: ever sees the context (spec 5.4/5.5). Overridden per subclass below.
    tier: str = "private"

    @abstractmethod
    def stream(self, messages: list[dict], max_tokens: int = 1024) -> AsyncIterator[str]:
        """Yields text deltas."""
        ...


class TemplateInferenceProvider(InferenceProvider):
    """Fully offline, zero-dependency inference — composes an extractive
    answer from the retrieved context instead of calling a model. No API key,
    no network. This is the spec's Local (offline) InferenceProvider cell —
    it exists so the whole platform can be demoed air-gapped, not to produce
    good answers."""

    async def stream(self, messages, max_tokens=1024):
        import re

        content = messages[-1]["content"] if messages else ""
        body = content.split("Question:")[0].replace("Context:", "").strip()
        sentences = re.split(r"(?<=[.!?])\s+", body)
        answer = " ".join(s for s in sentences[:3] if s) or "No relevant context was retrieved."
        for word in answer.split():
            yield word + " "


class GroqInferenceProvider(InferenceProvider):
    """Dev/demo hosted inference — real model quality without standing up
    vLLM. Not the spec's "private tier"; treat this as a stand-in for the
    public-tier last-mile call until a private vLLM endpoint exists."""

    tier = "public"

    def __init__(self, model: str | None = None):
        self._model = model or os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")
        self._api_key = os.environ.get("GROQ_API_KEY")
        if not self._api_key:
            raise RuntimeError("GROQ_API_KEY not set")

    async def stream(self, messages, max_tokens=1024):
        from groq import AsyncGroq

        client = AsyncGroq(api_key=self._api_key)
        response = await client.chat.completions.create(
            model=self._model, messages=messages, max_tokens=max_tokens, stream=True
        )
        async for chunk in response:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


class VLLMInferenceProvider(InferenceProvider):
    """Private tier — functional, not a stub. Any OpenAI-compatible endpoint
    (self-hosted vLLM, TGI, Ollama) works by pointing VLLM_BASE_URL at it;
    per spec section 5.4, swapping vLLM <-> a hosted provider is one
    base_url change, and this class is that seam."""

    tier = "private"

    def __init__(self, base_url: str | None = None, model: str | None = None):
        self._base_url = base_url or os.environ.get("VLLM_BASE_URL")
        self._model = model or os.environ.get("VLLM_MODEL", "local-model")
        if not self._base_url:
            raise RuntimeError("VLLM_BASE_URL not set")

    async def stream(self, messages, max_tokens=1024):
        from openai import AsyncOpenAI

        client = AsyncOpenAI(base_url=self._base_url, api_key=os.environ.get("VLLM_API_KEY", "not-needed"))
        response = await client.chat.completions.create(
            model=self._model, messages=messages, max_tokens=max_tokens, stream=True
        )
        async for chunk in response:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


class AzureOpenAIInferenceProvider(InferenceProvider):
    """Production stub — public tier via Azure OpenAI, egress-gated."""

    tier = "public"

    def __init__(self, *_, **__):
        raise NotImplementedError(
            "AzureOpenAIInferenceProvider: set AZURE_OPENAI_ENDPOINT + AZURE_OPENAI_KEY "
            "+ AZURE_OPENAI_DEPLOYMENT and implement stream() via the openai SDK's "
            "AzureOpenAI client. Route through governance.egress_gate() first."
        )

    def stream(self, messages, max_tokens=1024): ...


class BedrockInferenceProvider(InferenceProvider):
    """Production stub — public tier via AWS Bedrock, egress-gated."""

    tier = "public"

    def __init__(self, *_, **__):
        raise NotImplementedError(
            "BedrockInferenceProvider: requires boto3 bedrock-runtime and AWS "
            "credentials; implement stream() via InvokeModelWithResponseStream. "
            "Route through governance.egress_gate() first."
        )

    def stream(self, messages, max_tokens=1024): ...


class VertexInferenceProvider(InferenceProvider):
    """Production stub — public tier via Google Vertex AI, egress-gated."""

    tier = "public"

    def __init__(self, *_, **__):
        raise NotImplementedError(
            "VertexInferenceProvider: requires google-cloud-aiplatform and a GCP "
            "project; implement stream() via GenerativeModel.generate_content(stream=True). "
            "Route through governance.egress_gate() first."
        )

    def stream(self, messages, max_tokens=1024): ...


# --------------------------------------------------------------------------
# IdentityProvider — resolve principal + groups
# --------------------------------------------------------------------------


class IdentityProvider(ABC):
    @abstractmethod
    def resolve(self, headers: dict[str, str]) -> Principal: ...


class HeaderIdentityProvider(IdentityProvider):
    """Dev convenience only — trusts an X-User-Groups header. Per spec
    section 6's auth contract: in production, groups MUST come from a
    verified OIDC token, never from a client-supplied header. Never point
    this at anything but a local demo."""

    def resolve(self, headers: dict[str, str]) -> Principal:
        subject = headers.get("x-user-id", "dev-user")
        groups_header = headers.get("x-user-groups", "all")
        groups = [g.strip() for g in groups_header.split(",") if g.strip()]
        return Principal(subject=subject, groups=groups)


class OIDCIdentityProvider(IdentityProvider):
    """Production stub — Entra ID / Okta. Verifies a bearer JWT against the
    IdP's JWKS and reads groups from the validated token."""

    def __init__(self, *_, **__):
        raise NotImplementedError(
            "OIDCIdentityProvider: set OIDC_ISSUER + OIDC_AUDIENCE and verify the "
            "bearer token (e.g. via python-jose) against the IdP's JWKS before "
            "trusting any claim."
        )

    def resolve(self, headers): ...


def verify_embedder_manifest(embedder: Embedder, path: str | None = None) -> None:
    """Guards against silently corrupting retrieval by ingesting with one
    embedder and querying with another whose vectors aren't comparable
    (different model, different dimensionality) — spec 5.3: "query-time and
    ingest-time embeddings MUST match." Only meaningful for a persistent
    vector store; an in-memory store doesn't survive a restart anyway, so
    callers should only invoke this for ChromaVectorStore (or its production
    successors)."""
    manifest_path = Path(path or os.environ.get("CHROMA_PATH", "./data/chroma")) / "embedder_manifest.json"
    current = {"provider": type(embedder).__name__, "dimensions": embedder.dimensions}
    if manifest_path.exists():
        recorded = json.loads(manifest_path.read_text())
        if recorded != current:
            raise RuntimeError(
                f"Embedder mismatch: this vector store was populated with {recorded}, but the "
                f"app is now configured with {current}. Re-ingest, or set EMBEDDER_PROVIDER back "
                f"to match — mixing embedding spaces silently produces meaningless similarity scores."
            )
    else:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(current))


# --------------------------------------------------------------------------
# Factory — env-var driven provider selection
# --------------------------------------------------------------------------

_EMBEDDERS = {
    "hashed": HashedEmbedder,
    "sentence-transformers": SentenceTransformerEmbedder,
    "azure-foundry": AzureFoundryEmbedder,
    "bedrock": BedrockTitanEmbedder,
    "vertex": VertexEmbedder,
}

_VECTOR_STORES = {
    "in-memory": InMemoryCosineVectorStore,
    "chroma": ChromaVectorStore,
    "pgvector": PgVectorStore,
    "qdrant": QdrantVectorStore,
    "milvus": MilvusVectorStore,
}

_INFERENCE_PROVIDERS = {
    "template": TemplateInferenceProvider,
    "groq": GroqInferenceProvider,
    "vllm": VLLMInferenceProvider,
    "azure-openai": AzureOpenAIInferenceProvider,
    "bedrock": BedrockInferenceProvider,
    "vertex": VertexInferenceProvider,
}

_IDENTITY_PROVIDERS = {
    "header": HeaderIdentityProvider,
    "oidc": OIDCIdentityProvider,
}


def get_embedder() -> Embedder:
    name = os.environ.get("EMBEDDER_PROVIDER", "sentence-transformers")
    try:
        return _EMBEDDERS[name]()
    except KeyError:
        raise ValueError(f"Unknown EMBEDDER_PROVIDER '{name}'. Options: {list(_EMBEDDERS)}") from None


def get_vector_store() -> VectorStore:
    name = os.environ.get("VECTOR_STORE_PROVIDER", "chroma")
    try:
        return _VECTOR_STORES[name]()
    except KeyError:
        raise ValueError(f"Unknown VECTOR_STORE_PROVIDER '{name}'. Options: {list(_VECTOR_STORES)}") from None


def get_inference_provider() -> InferenceProvider:
    default = "groq" if os.environ.get("GROQ_API_KEY") else "template"
    name = os.environ.get("INFERENCE_PROVIDER", default)
    try:
        return _INFERENCE_PROVIDERS[name]()
    except KeyError:
        raise ValueError(f"Unknown INFERENCE_PROVIDER '{name}'. Options: {list(_INFERENCE_PROVIDERS)}") from None


def get_identity_provider() -> IdentityProvider:
    name = os.environ.get("IDENTITY_PROVIDER", "header")
    try:
        return _IDENTITY_PROVIDERS[name]()
    except KeyError:
        raise ValueError(f"Unknown IDENTITY_PROVIDER '{name}'. Options: {list(_IDENTITY_PROVIDERS)}") from None
