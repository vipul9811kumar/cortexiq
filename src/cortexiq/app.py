"""
Phase 0-6 wiring: the provider seam (Phase 0), the domain registry and
retrieval-time ACL enforcement (Phase 1), the governance rail (Phase 2), RAG
core hardening (Phase 3), the CI quality gate (Phase 4, evals.py — not
imported here, it exercises this app from the outside), the observability &
control plane (Phase 5), and the connector SDK (Phase 6, spec section 5.1) —
a domain's blueprint declares which sources it ingests from; POST /ingest
handles the "upload" source, POST /ingest/{domain}/sync handles every other
connector type via the same chunk/redact/embed/upsert pipeline.

Agentic multi-domain planning (an LLM deciding which domains are relevant,
rather than fanning out to every domain the caller can see) is a further
hardening step not built yet; today's "routing" is: hybrid-retrieve+rerank
within each visible domain, then merge across domains by rerank score.

Run: uvicorn src.cortexiq.app:app --reload --port 8100
"""
import dataclasses
import hashlib
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from prometheus_fastapi_instrumentator import Instrumentator

from .connectors import RawDocument, get_connector
from .governance import EgressDecision, audit, egress_gate, read_recent, redact_pii
from .models import Chunk
from .observability import (
    CHAT_ERRORS,
    CHUNKS_INDEXED,
    EMBED_SECONDS,
    QUERY_LATENCY,
    TOKENS_PER_SECOND,
    TTFT,
    finops_summary,
    read_feedback,
    record_egress,
    record_feedback,
    record_query,
    timer,
)
from .providers import (
    ChromaVectorStore,
    get_embedder,
    get_identity_provider,
    get_inference_provider,
    get_vector_store,
    verify_embedder_manifest,
)
from .rag import BM25Index, build_citations, get_reranker, hybrid_retrieve, min_relevance_score
from .registry import Domain, DomainRegistry
from .textutils import chunk_text, load_text

load_dotenv()

app = FastAPI(title="CortexIQ Enterprise", version="0.6.0-phase6")
# GET /metrics — Prometheus scrape endpoint (spec section 6 API contract) —
# plus automatic per-endpoint request count/latency instrumentation.
Instrumentator().instrument(app).expose(app)

_embedder = None
_vector_store = None
_identity_provider = None
_registry = None
_bm25_index = None
_reranker = None


def resources():
    global _embedder, _vector_store, _identity_provider
    if _embedder is None:
        _embedder = get_embedder()
    if _vector_store is None:
        _vector_store = get_vector_store()
        if isinstance(_vector_store, ChromaVectorStore):
            verify_embedder_manifest(_embedder)
    if _identity_provider is None:
        _identity_provider = get_identity_provider()
    return _embedder, _vector_store, _identity_provider


def registry() -> DomainRegistry:
    global _registry
    if _registry is None:
        _registry = DomainRegistry()
    return _registry


def bm25_index() -> BM25Index:
    global _bm25_index
    if _bm25_index is None:
        _bm25_index = BM25Index()
    return _bm25_index


def reranker():
    global _reranker
    if _reranker is None:
        _reranker = get_reranker()
    return _reranker


def _resolve_principal(request: Request):
    _, _, identity_provider = resources()
    return identity_provider.resolve({k.lower(): v for k, v in request.headers.items()})


def _require_viewer_group(request: Request, env_var: str = "AUDIT_VIEWER_GROUPS", default: str = "leadership"):
    """Shared gate for operational-data endpoints (/audit, /feedback,
    /finops) — this data is itself governed, not a public debug surface."""
    principal = _resolve_principal(request)
    raw_groups = os.environ.get(env_var, default).split(",")
    viewer_groups = {g.strip() for g in raw_groups if g.strip()}
    if not viewer_groups & set(principal.groups):
        raise HTTPException(status_code=403, detail=f"'{principal.subject}' is not authorized to view this data")
    return principal


@app.get("/", response_class=HTMLResponse)
async def root():
    frontend = Path("frontend/enterprise.html")
    if frontend.exists():
        return HTMLResponse(frontend.read_text())
    return HTMLResponse("<h1>CortexIQ Enterprise API running. frontend/enterprise.html not found.</h1>")


@app.get("/health")
async def health():
    embedder, vector_store, identity_provider = resources()
    for domain in registry().all():
        CHUNKS_INDEXED.labels(domain=domain.name).set(vector_store.count(domain=domain.name))
    return {
        "status": "ok",
        "providers": {
            "embedder": type(embedder).__name__,
            "vector_store": type(vector_store).__name__,
            "identity": type(identity_provider).__name__,
        },
        "domains_registered": len(registry().all()),
        "chunks_indexed": vector_store.count(),
    }


@app.get("/domains")
async def list_domains():
    return {
        "domains": [
            {
                "name": d.name,
                "owner_group": d.owner_group,
                "description": d.description,
                "acl": d.acl,
                "sensitivity": d.sensitivity,
                "sources": [s.get("type") for s in d.sources],
            }
            for d in registry().all()
        ]
    }


def _authorize_ingest(domain: str, principal) -> Domain:
    domain_config = registry().get(domain)
    if domain_config is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown domain '{domain}'. Add config/domains/{domain}.yaml first (see _blueprint.yaml).",
        )
    if not registry().can_ingest(domain, principal.groups):
        raise HTTPException(
            status_code=403,
            detail=(
                f"'{principal.subject}' is not authorized to ingest into domain '{domain}' "
                f"(owner_group='{domain_config.owner_group}')"
            ),
        )
    return domain_config


def _ingest_documents(domain: str, domain_config: Domain, embedder, vector_store, documents: list[RawDocument]):
    """Shared by POST /ingest (the 'upload' source) and POST /ingest/{domain}/sync
    (every other connector) — same chunk -> redact -> embed -> ACL-tag ->
    upsert pipeline regardless of where the document came from."""
    ingested = []
    for doc in documents:
        if not doc.text.strip():
            continue
        raw_chunks = chunk_text(doc.text, doc.source)
        # PII redaction happens here, before the text is ever embedded or
        # stored — redacted text is what gets vectorized, so raw PII never
        # enters the vector store (spec 5.5: "PII detection + redaction at
        # ingest"). See governance.redact_pii for the production TODO.
        redactions = [redact_pii(c["text"]) for c in raw_chunks]
        texts = [redacted for redacted, _ in redactions]
        embeddings = embedder.embed(texts)
        chunks = []
        pii_hits = 0
        for c, (redacted_text, pii_types), emb in zip(raw_chunks, redactions, embeddings):
            if pii_types:
                pii_hits += 1
            default_link = f"/domains/{domain}/sources/{doc.source}#chunk-{c['chunk_index']}"
            metadata = {"deep_link": doc.deep_link or default_link, **doc.metadata}
            if pii_types:
                metadata["pii_types"] = pii_types
            chunks.append(
                Chunk(
                    id=hashlib.md5(f"{domain}:{doc.source}:{c['chunk_index']}".encode()).hexdigest(),
                    text=redacted_text,
                    domain=domain,
                    source=c["source"],
                    acl=domain_config.acl,
                    sensitivity=domain_config.sensitivity,
                    embedding=emb,
                    metadata=metadata,
                )
            )
        vector_store.upsert(chunks)
        bm25_index().add(chunks)
        ingested.append({"file": doc.source, "chunks": len(chunks), "chunks_with_pii_redacted": pii_hits})

    CHUNKS_INDEXED.labels(domain=domain).set(vector_store.count(domain=domain))
    return ingested


@app.post("/ingest")
async def ingest(request: Request, domain: str = Form(...), files: list[UploadFile] = File(...)):
    embedder, vector_store, _ = resources()
    principal = _resolve_principal(request)
    domain_config = _authorize_ingest(domain, principal)

    if not any(s.get("type") == "upload" for s in domain_config.sources):
        raise HTTPException(
            status_code=400,
            detail=f"domain '{domain}' does not declare an 'upload' source in its blueprint — "
            f"see config/domains/{domain}.yaml. Use POST /ingest/{domain}/sync for its configured source(s).",
        )

    upload_dir = Path("./data/uploads") / domain
    upload_dir.mkdir(parents=True, exist_ok=True)

    documents = []
    for upload in files:
        if not upload.filename.endswith((".md", ".txt", ".pdf")):
            continue
        dest = upload_dir / upload.filename
        dest.write_bytes(await upload.read())
        text = load_text(dest)
        if text.strip():
            documents.append(RawDocument(text=text, source=upload.filename))

    ingested = _ingest_documents(domain, domain_config, embedder, vector_store, documents)
    return {"domain": domain, "ingested": ingested, "total_chunks": vector_store.count(domain=domain)}


@app.post("/ingest/{domain}/sync")
async def sync_domain(domain: str, request: Request):
    """Triggers ingestion for every non-'upload' source in the domain's
    blueprint (spec 5.1: "Trigger/refresh domain ingestion"). Connectors
    that aren't implemented yet (everything except UploadConnector today)
    surface as a 501 with the exact NotImplementedError detail — a clear,
    actionable failure rather than a silent no-op or a generic 500."""
    embedder, vector_store, _ = resources()
    principal = _resolve_principal(request)
    domain_config = _authorize_ingest(domain, principal)

    non_upload_sources = [s for s in domain_config.sources if s.get("type") != "upload"]
    if not non_upload_sources:
        raise HTTPException(
            status_code=400, detail=f"domain '{domain}' has no non-upload sources configured to sync"
        )

    synced = []
    for source_config in non_upload_sources:
        try:
            connector = get_connector(source_config)
            documents = connector.discover()
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except NotImplementedError as e:
            raise HTTPException(status_code=501, detail=str(e)) from e
        ingested = _ingest_documents(domain, domain_config, embedder, vector_store, documents)
        synced.append({"source_type": source_config.get("type"), "ingested": ingested})

    return {"domain": domain, "synced": synced}


@app.post("/chat")
async def chat(request: Request):
    request_start = time.perf_counter()
    body = await request.json()
    question = body.get("question")
    top_k = body.get("top_k", 4)
    requested_domain = body.get("domain")
    if not question:
        raise HTTPException(status_code=400, detail="question is required")

    embedder, vector_store, _ = resources()
    principal = _resolve_principal(request)
    visible = registry().visible_to(principal.groups)

    if requested_domain:
        domain_config = registry().get(requested_domain)
        if domain_config is None:
            raise HTTPException(status_code=404, detail=f"Unknown domain '{requested_domain}'")
        if domain_config not in visible:
            raise HTTPException(
                status_code=403,
                detail=f"'{principal.subject}' is not authorized to query domain '{requested_domain}'",
            )
        target_domains = [domain_config]
    else:
        target_domains = visible

    if not target_domains:
        raise HTTPException(status_code=403, detail="No domains visible to this principal's groups")

    with timer(EMBED_SECONDS):
        query_embedding = embedder.embed([question])[0]

    retrieved = []
    for domain_config in target_domains:
        # Re-asserted here (not just relied on from the fan-out scope above) —
        # defence in depth per spec 5.5: ACL is checked again at the point a
        # chunk is actually pulled, not just when a domain is selected.
        # hybrid_retrieve fuses dense vector + BM25 keyword results (RRF)
        # and reranks the fused set before this domain's candidates are
        # pooled with every other visible domain's.
        retrieved.extend(
            hybrid_retrieve(
                question,
                query_embedding,
                domain_config.name,
                vector_store,
                bm25_index(),
                reranker(),
                allowed_groups=principal.groups,
                candidate_k=max(top_k * 4, 8),
            )
        )
    # Rerank scores are comparable across domains (same model, same query) —
    # a single global sort is enough to pick the final top_k across domains.
    retrieved.sort(key=lambda r: r.score, reverse=True)
    retrieved = retrieved[:top_k]

    if not retrieved:
        raise HTTPException(status_code=400, detail="No documents ingested yet for domains visible to you.")

    domains_queried = [d.name for d in target_domains]

    # Relevance floor: the top-ranked result can still be the "least bad"
    # candidate in a domain that has nothing to do with the question — an
    # extractive/offline provider has no judgment to catch that itself, so
    # refuse to force an answer rather than echo an irrelevant chunk as if
    # it were one. Still logged to the audit trail (visibility into "what
    # are people asking that we have no content for" is useful on its own).
    if retrieved[0].score < min_relevance_score(reranker()):
        no_match_decision = EgressDecision(
            allowed=True, tier="n/a", reason="no result above relevance floor", redactions_applied=[]
        )
        audit(principal, question, domains_queried, [], no_match_decision, "none")

        async def no_match_stream():
            preamble = {"sources": [], "citations": [], "principal": principal.subject}
            yield f"data: {json.dumps(preamble)}\n\n"
            message = "I don't have information about that in the departments you have access to."
            for word in message.split():
                yield f"data: {json.dumps({'token': word + ' '})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(no_match_stream(), media_type="text/event-stream")

    context = "\n\n---\n\n".join(
        f"[Source: {r.chunk.domain}/{r.chunk.source}]\n{r.chunk.text}" for r in retrieved
    )

    inference_provider = get_inference_provider()
    sources = list(dict.fromkeys(f"{r.chunk.domain}/{r.chunk.source}" for r in retrieved))
    citations = [dataclasses.asdict(c) for c in build_citations(retrieved)]

    # Egress/DLP gate (spec 5.4/5.5): private tier passes through untouched;
    # public tier redacts PII and blocks outright if any retrieved chunk is
    # 'restricted'. Logged either way, allowed or not.
    gated_context, egress_decision = egress_gate(
        context, [r.chunk for r in retrieved], getattr(inference_provider, "tier", "private")
    )
    audit(principal, question, domains_queried, sources, egress_decision, type(inference_provider).__name__)
    record_egress(egress_decision.tier, egress_decision.allowed)

    if not egress_decision.allowed:
        raise HTTPException(status_code=403, detail=f"Egress blocked: {egress_decision.reason}")

    messages = [
        {
            "role": "system",
            "content": (
                "Answer using ONLY the provided context. Every claim must be attributable to a "
                "[Source: ...] tag in the context above — if the context doesn't fully support an "
                "answer, say so instead of guessing. Cite sources at the end."
            ),
        },
        {"role": "user", "content": f"Context:\n{gated_context}\n\nQuestion: {question}"},
    ]

    async def event_stream():
        preamble = {"sources": sources, "citations": citations, "principal": principal.subject}
        yield f"data: {json.dumps(preamble)}\n\n"

        gen_start = time.perf_counter()
        first_token_time = None
        token_count = 0
        try:
            async for delta in inference_provider.stream(messages):
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                    TTFT.observe(first_token_time - gen_start)
                token_count += 1
                yield f"data: {json.dumps({'token': delta})}\n\n"
        except Exception as e:
            CHAT_ERRORS.inc()
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
            return
        finally:
            elapsed = time.perf_counter() - gen_start
            if elapsed > 0 and token_count > 0:
                TOKENS_PER_SECOND.observe(token_count / elapsed)
            record_query(domains_queried, type(inference_provider).__name__, token_count)
            QUERY_LATENCY.observe(time.perf_counter() - request_start)

        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/audit")
async def read_audit_log(request: Request, limit: int = 50):
    _require_viewer_group(request)
    return {"entries": read_recent(limit)}


@app.post("/feedback")
async def submit_feedback(request: Request):
    """Thumbs up/down -> review queue (spec 5.6). Not gated on submission —
    any authenticated principal can rate an answer they received; reading
    the queue back (below) is gated like the audit log."""
    body = await request.json()
    rating = body.get("rating")
    question = body.get("question")
    domain = body.get("domain", "")
    comment = body.get("comment")
    if rating not in ("up", "down") or not question:
        raise HTTPException(status_code=400, detail="rating ('up'|'down') and question are required")
    principal = _resolve_principal(request)
    return record_feedback(principal.subject, domain, question, rating, comment)


@app.get("/feedback")
async def list_feedback(request: Request, limit: int = 50, rating: str | None = None):
    _require_viewer_group(request)
    return {"entries": read_feedback(limit, rating)}


@app.get("/finops")
async def finops_report(request: Request):
    """Per-domain query count + estimated spend — chargeback/showback
    (spec 5.6). See observability.record_query for the attribution
    simplification this report is built on."""
    _require_viewer_group(request)
    return {"domains": finops_summary()}
