"""
Phase 3: FastAPI server — wraps the RAG pipeline in an HTTP API.

Run: uvicorn src.api:app --reload --port 8000

Endpoints:
  POST /chat          stream a RAG answer (SSE)
  POST /ingest        ingest uploaded documents
  GET  /health        check server + collection status
  GET  /docs          FastAPI auto-generated docs (great for learning the API shape)

Key concept: Server-Sent Events (SSE) let the browser receive streaming tokens
over a plain HTTP connection — no WebSocket needed.
"""

import os
import asyncio
from pathlib import Path
from dotenv import load_dotenv

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import chromadb
from sentence_transformers import SentenceTransformer
from groq import AsyncGroq

load_dotenv()

app = FastAPI(
    title="CortexIQ",
    description="Enterprise Knowledge Intelligence Platform",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load models once at startup — loading per-request would be very slow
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
    return _embedder, _collection


class ChatRequest(BaseModel):
    question: str
    top_k: int = 4


@app.get("/health")
async def health():
    _, collection = get_resources()
    return {
        "status": "ok",
        "model": os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant"),
        "chunks_indexed": collection.count(),
    }


@app.post("/chat")
async def chat(req: ChatRequest):
    """Stream a RAG answer as Server-Sent Events."""
    if not os.environ.get("GROQ_API_KEY"):
        raise HTTPException(status_code=500, detail="GROQ_API_KEY not configured")

    embedder, collection = get_resources()

    if collection.count() == 0:
        raise HTTPException(status_code=400, detail="No documents ingested yet. POST to /ingest first.")

    query_embedding = await asyncio.to_thread(
        lambda: embedder.encode([req.question])[0].tolist()
    )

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
        import json
        client = AsyncGroq(api_key=os.environ["GROQ_API_KEY"])
        unique_sources = list(dict.fromkeys(sources))
        yield f"data: {json.dumps({'sources': unique_sources})}\n\n"

        stream = await client.chat.completions.create(
            model=os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant"),
            messages=messages,
            max_tokens=1024,
            stream=True,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield f"data: {json.dumps({'token': delta})}\n\n"

        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/ingest")
async def ingest_files(files: list[UploadFile] = File(...)):
    """Upload and ingest documents into ChromaDB."""
    from src.ingest import chunk_text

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

        from src.ingest import load_text
        import hashlib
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

    return {"ingested": ingested, "total_chunks": collection.count()}


# Serve the frontend at /
@app.get("/", response_class=HTMLResponse)
async def root():
    frontend = Path("frontend/index.html")
    if frontend.exists():
        return HTMLResponse(frontend.read_text())
    return HTMLResponse("<h1>DocuMind API running. Frontend not found.</h1>")
