---
title: CortexIQ
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# CortexIQ

**Enterprise Knowledge Intelligence Platform** — self-hosted RAG over your team's documents, with a pluggable inference backend and a clean audit trail.

Built as both a learning vehicle for LLM inference serving and a demonstrable enterprise product.

---

## What it does

Point CortexIQ at your internal documentation (Confluence exports, Markdown wikis, PDFs) and your team can ask questions and get answers grounded in those documents, with citations showing exactly which source was used.

The inference backend is pluggable — Groq API for development, self-hosted vLLM for production, or any OpenAI-compatible endpoint.

---

## Phases (learning + building in parallel)

| Phase | Capability | Command |
|-------|-----------|---------|
| 1 | Streaming inference — learn TTFT and tokens/sec | `make chat` |
| 2 | RAG pipeline — ingest docs, query with citations | `make ingest` / `make ask Q="..."` |
| 3 | API server + browser UI | `make serve` |
| 4 | vLLM benchmarking — continuous batching, quantization | `notebooks/vllm_benchmark.ipynb` on Colab |
| 5 | Observability + deploy — Prometheus, HF Spaces | TBD |

---

## Setup

```bash
cp .env.example .env
# Add GROQ_API_KEY (free at console.groq.com)

make install
make chat       # Phase 1 — first inference call
make ingest     # Phase 2 — embed docs/
make ask Q="how does KV cache work?"
make serve      # Phase 3 — browser UI on :8000
```

---

## Stack

| Layer | Development | Production path |
|-------|------------|-----------------|
| Inference | Groq API (free) | Self-hosted vLLM |
| Embeddings | sentence-transformers (CPU) | GPU-accelerated or API |
| Vector DB | ChromaDB (embedded) | ChromaDB / Weaviate / pgvector |
| API | FastAPI + SSE streaming | FastAPI on K8s |
| Frontend | Single HTML file | Next.js / React |
| Auth | (Phase 5) | JWT + OIDC / SSO |

---

## Project layout

```
src/
  chat.py       Streaming chat client (Phase 1)
  ingest.py     Document ingestion pipeline (Phase 2)
  rag.py        Retrieval + answer with citations (Phase 2)
  api.py        FastAPI server with SSE streaming (Phase 3)
frontend/
  index.html    Browser chat UI
docs/
  inference_concepts.md   KV cache, batching, quantization — Phase 1 reference + first test doc
  vllm_overview.md        vLLM architecture and serving concepts
notebooks/
  vllm_benchmark.ipynb    Colab: throughput benchmarks, quantization comparison
```
