"""
Phase 3 + 5: FastAPI server with Prometheus observability.

Run: uvicorn src.api:app --reload --port 8000

Endpoints:
  POST /chat          stream a RAG answer (SSE)
  POST /ingest        ingest uploaded documents
  GET  /health        server + collection status
  GET  /metrics       Prometheus metrics scrape endpoint
  GET  /docs          auto-generated OpenAPI docs
"""

import json
import os
import time
import asyncio
from pathlib import Path
from dotenv import load_dotenv

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, HTMLResponse
from pydantic import BaseModel
import chromadb
from sentence_transformers import SentenceTransformer
from groq import AsyncGroq
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Histogram, Counter, Gauge

load_dotenv()

app = FastAPI(
    title="CortexIQ",
    description="Enterprise Knowledge Intelligence Platform",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Prometheus custom metrics ---
# These are the numbers a Grafana dashboard would show in production.

TTFT = Histogram(
    "cortexiq_ttft_seconds",
    "Time to first token per chat request",
    buckets=[0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0],
)
TOKENS_PER_SEC = Histogram(
    "cortexiq_tokens_per_second",
    "Token generation throughput per chat request",
    buckets=[10, 25, 50, 100, 200, 500],
)
EMBED_SECONDS = Histogram(
    "cortexiq_embed_seconds",
    "Query embedding latency",
    buckets=[0.01, 0.05, 0.1, 0.2, 0.5],
)
CHUNKS_INDEXED = Gauge(
    "cortexiq_chunks_indexed_total",
    "Total document chunks in the vector store",
)
CHAT_ERRORS = Counter(
    "cortexiq_chat_errors_total",
    "Total chat requests that resulted in an error",
)

# Wire up automatic HTTP metrics (request count, latency, status codes per endpoint)
Instrumentator().instrument(app).expose(app)

# --- Resource singletons ---

_embedder: SentenceTransformer | None = None
_db_client: chromadb.ClientAPI | None = None
_collection = None


def get_resources():
    global _embedder, _db_client, _collection
    if _embedder is None:
        _embedder = SentenceTransformer(os.environ.get("EMBED_MODEL", "all-MiniLM-L6-v2"))
    if _db_client is None:
        _db_client = chromadb.PersistentClient(path=os.environ.get("CHROMA_PATH", "./data/chroma"))
        _collection = _db_client.get_or_create_collection("documind")
        CHUNKS_INDEXED.set(_collection.count())
    return _embedder, _collection


# --- Endpoints ---

class ChatRequest(BaseModel):
    question: str
    top_k: int = 4


@app.get("/health")
async def health():
    _, collection = get_resources()
    count = collection.count()
    CHUNKS_INDEXED.set(count)
    return {
        "status": "ok",
        "model": os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant"),
        "chunks_indexed": count,
    }


@app.post("/chat")
async def chat(req: ChatRequest):
    """Stream a RAG answer as Server-Sent Events."""
    if not os.environ.get("GROQ_API_KEY"):
        raise HTTPException(status_code=500, detail="GROQ_API_KEY not configured")

    embedder, collection = get_resources()

    if collection.count() == 0:
        raise HTTPException(status_code=400, detail="No documents ingested yet.")

    # Embed the query and record latency
    t_embed = time.perf_counter()
    query_embedding = await asyncio.to_thread(
        lambda: embedder.encode([req.question])[0].tolist()
    )
    EMBED_SECONDS.observe(time.perf_counter() - t_embed)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(req.top_k, collection.count()),
        include=["documents", "metadatas"],
    )

    chunks = results["documents"][0]
    sources = [m["source"] for m in results["metadatas"][0]]

    context = "\n\n---\n\n".join(
        f"[Source: {src}]\n{chunk}" for chunk, src in zip(chunks, sources)
    )
    messages = [
        {
            "role": "system",
            "content": (
                "Answer using ONLY the provided context. "
                "If the answer isn't in the context, say so. "
                "Cite sources at the end."
            ),
        },
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {req.question}"},
    ]

    async def event_stream():
        client = AsyncGroq(api_key=os.environ["GROQ_API_KEY"])
        unique_sources = list(dict.fromkeys(sources))
        yield f"data: {json.dumps({'sources': unique_sources})}\n\n"

        t_start = time.perf_counter()
        first_token_time = None
        token_count = 0

        try:
            stream = await client.chat.completions.create(
                model=os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant"),
                messages=messages,
                max_tokens=1024,
                stream=True,
            )
            async for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    if first_token_time is None:
                        first_token_time = time.perf_counter()
                        TTFT.observe(first_token_time - t_start)
                    token_count += 1
                    yield f"data: {json.dumps({'token': delta})}\n\n"

        except Exception as e:
            CHAT_ERRORS.inc()
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
            return

        finally:
            elapsed = time.perf_counter() - t_start
            if elapsed > 0 and token_count > 0:
                TOKENS_PER_SEC.observe(token_count / elapsed)

        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/ingest")
async def ingest_files(files: list[UploadFile] = File(...)):
    """Upload and ingest documents into ChromaDB."""
    from src.ingest import chunk_text, load_text
    import hashlib

    embedder, collection = get_resources()
    upload_dir = Path("./data/uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)

    ingested = []
    for upload in files:
        if not upload.filename.endswith((".md", ".txt", ".pdf")):
            continue

        dest = upload_dir / upload.filename
        content = await upload.read()
        dest.write_bytes(content)

        text = load_text(dest)
        if not text.strip():
            continue

        chunks = chunk_text(text, upload.filename)
        texts = [c["text"] for c in chunks]
        embeddings = await asyncio.to_thread(
            lambda: embedder.encode(texts).tolist()
        )
        ids = [
            hashlib.md5(f"{upload.filename}:{c['chunk_index']}".encode()).hexdigest()
            for c in chunks
        ]
        metadatas = [{"source": c["source"], "chunk_index": c["chunk_index"]} for c in chunks]
        collection.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
        ingested.append({"file": upload.filename, "chunks": len(chunks)})

    total = collection.count()
    CHUNKS_INDEXED.set(total)
    return {"ingested": ingested, "total_chunks": total}


@app.get("/", response_class=HTMLResponse)
async def root():
    frontend = Path("frontend/index.html")
    if frontend.exists():
        return HTMLResponse(frontend.read_text())
    return HTMLResponse("<h1>CortexIQ API running. Frontend not found.</h1>")
