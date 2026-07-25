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

**Enterprise Knowledge Mesh Intelligence Platform** — self-hosted RAG over your team's documents, with a pluggable inference backend, department-level access control, and a clean audit trail.

Built as a demonstrable enterprise product.

---

## CortexIQ Enterprise (`src/cortexiq/`)

The production-track build — a governed, multi-department RAG platform with domain-level ACL,
PII redaction, an audit trail, hybrid retrieval, a connector SDK, and a Kubernetes deployment path.


```bash
make install-dev
make serve-enterprise         # http://localhost:8100 — boots fully offline, no API key needed
make demo-seed                # pre-load demo content (in a second terminal)
```

**Stakeholder demo:** [docs/demo-runbook.md](docs/demo-runbook.md) is the full script — identities,
talking points, and what to click, beat by beat.

**Everything else:**
- `make test` / `make lint` — 75+ tests, all offline, gate CI (`.github/workflows/ci.yml`)
- `make serve-enterprise-docker` — the containerized demo stack (app + Prometheus + Grafana)
- `make helm-lint` — validates `deploy/helm/cortexiq`, the production deployment path
- `config/domains/*.yaml` — the department registry; copying `_blueprint.yaml` onboards a new one, no code change

### Architecture

Every external dependency — embedder, vector store, inference model, identity provider — sits
behind an interface in `providers.py`, selected by environment variable. Nothing else in the
codebase imports a cloud SDK directly.

```mermaid
flowchart LR
    UI["Browser UI<br/>frontend/enterprise.html"]

    subgraph App["FastAPI app — src/cortexiq/app.py"]
        direction TB
        REG["DomainRegistry<br/>config/domains/*.yaml"]
        RET["Hybrid retrieval<br/>BM25 + vector → RRF fuse → rerank"]
        GOV["Governance rail<br/>PII redact · egress/DLP gate · audit log"]
    end

    subgraph Seam["Provider seam (env-var selected)"]
        direction TB
        EMB["Embedder<br/>hashed / sentence-transformers / azure / bedrock / vertex"]
        VS["VectorStore<br/>in-memory / chroma / pgvector / qdrant / milvus"]
        INF["InferenceProvider<br/>template / groq / vllm / azure / bedrock / vertex"]
        ID["IdentityProvider<br/>header (dev) / oidc"]
    end

    CONN["Connector SDK<br/>upload · confluence · sharepoint · slack · github · salesforce"]
    OBS["Observability<br/>Prometheus /metrics · FinOps · feedback"]

    UI -->|POST /chat, /ingest| App
    ID --> App
    CONN -->|chunk → redact → embed → ACL-tag| VS
    RET --> EMB
    RET --> VS
    GOV --> INF
    App --> OBS
```

A `/chat` request: resolve the caller's identity, restrict retrieval to the domains they're
entitled to (re-checked again at the chunk level — defence in depth), fuse hybrid retrieval
results, then gate what's allowed to leave the perimeter before the model ever sees it.

```mermaid
sequenceDiagram
    participant U as Alice (eng-team)
    participant API as FastAPI /chat
    participant ID as IdentityProvider
    participant REG as DomainRegistry
    participant RET as Hybrid retrieval
    participant GOV as Governance rail
    participant LLM as InferenceProvider

    U->>API: POST /chat {question}
    API->>ID: resolve(headers)
    ID-->>API: Principal{subject, groups}
    API->>REG: visible_to(groups)
    REG-->>API: [engineering] (hr, legal excluded)
    API->>RET: hybrid_retrieve(question, domain, allowed_groups)
    RET-->>API: ranked chunks, ACL re-checked
    API->>GOV: egress_gate(context, tier)
    GOV-->>API: redacted context + decision
    GOV-->>GOV: audit(principal, question, sources, decision)
    API->>LLM: stream(messages)
    LLM-->>API: token deltas
    API-->>U: SSE stream + citations
```

### Data mesh — departments own their data

Adding a department is a YAML file, not a code change (copy `_blueprint.yaml`). Each domain
declares its own owner, ACL, sensitivity label, and ingestion sources; the registry is the single
source of truth ACL enforcement reads from, at both the domain-fanout level and the individual
chunk level.

```mermaid
flowchart TB
    subgraph Registry["DomainRegistry — config/domains/*.yaml"]
        ENG["engineering<br/>acl: eng-team, leadership<br/>sensitivity: internal<br/>source: upload"]
        HR["hr<br/>acl: hr-team, leadership<br/>sensitivity: confidential<br/>source: upload"]
        LEGAL["legal<br/>acl: legal-team, leadership<br/>sensitivity: confidential<br/>source: confluence"]
    end

    Alice["Alice — eng-team"] --> ENG
    Bob["Bob — hr-team"] --> HR
    Carol["Carol — legal-team"] --> LEGAL
    Priya["Priya — leadership"] --> ENG
    Priya --> HR
    Priya --> LEGAL
```

### Deployment path

`docker-compose.enterprise.yml` is the day-to-day demo runtime; `deploy/helm/cortexiq` proves the
production path (autoscaling, secrets from a vault, domain configs from a ConfigMap — not baked
into the image or chart).

```mermaid
flowchart LR
    subgraph Local["Local demo — docker-compose.enterprise.yml"]
        APP1["cortexiq-enterprise :8100"] --> PROM1["Prometheus :9091"] --> GRAF1["Grafana :3001"]
    end

    subgraph K8s["Production — deploy/helm/cortexiq"]
        CM["ConfigMap<br/>cortexiq-domains"] --> DEPLOY["Deployment<br/>+ HPA"]
        SEC["Secret<br/>cortexiq-secrets (vault-managed)"] --> DEPLOY
        SVC["Service / Ingress"] --> DEPLOY
        DEPLOY --> SM["ServiceMonitor"]
    end
```

### Build phases (`src/cortexiq/`)

| Phase | Capability | Where |
|-------|-----------|-------|
| 0 | Provider seam — pluggable embedder / vector store / inference / identity | `providers.py` |
| 1 | Domain registry + retrieval-time ACL | `registry.py` |
| 2 | Governance rail — PII redaction, egress/DLP gate, audit log | `governance.py` |
| 3 | RAG core hardening — hybrid retrieval (BM25 + vector, RRF-fused), reranking, citations | `rag.py` |
| 4 | CI quality gate — recall@k, faithfulness, ACL regression suite | `evals.py`, `.github/workflows/ci.yml` |
| 5 | Observability & control plane — Prometheus metrics, FinOps, feedback loop | `observability.py` |
| 6 | Connector SDK — pluggable ingestion sources | `connectors.py` |

---

## What it does (learning-phase app, `src/`)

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
| Inference | Groq API (free) / offline template | Self-hosted vLLM, or Azure OpenAI / Bedrock / Vertex |
| Embeddings | sentence-transformers (CPU) / offline hashed | GPU-accelerated or API |
| Vector DB | ChromaDB (embedded) / in-memory | ChromaDB / pgvector / Qdrant / Milvus |
| Keyword search | BM25 (in-process, stdlib) | Same, or OpenSearch/Elasticsearch at scale |
| API | FastAPI + SSE streaming | FastAPI on Kubernetes (Helm) |
| Frontend | Single HTML file | Same, or Next.js / React |
| Identity | Dev header (`X-User-Groups`) | OIDC (Entra ID / Okta) |
| Governance | PII redaction, egress gate, audit log | Same + WORM-backed audit storage |
| Observability | Prometheus + Grafana (Docker Compose) | Same, scraped in-cluster via ServiceMonitor |

---

## Project layout

```
src/
  chat.py       Streaming chat client (Phase 1)
  ingest.py     Document ingestion pipeline (Phase 2)
  rag.py        Retrieval + answer with citations (Phase 2)
  api.py        FastAPI server with SSE streaming (Phase 3)
  cortexiq/     CortexIQ Enterprise — governed multi-department RAG platform
    app.py           FastAPI app — /chat, /ingest, /domains, /audit, /feedback, /finops
    providers.py      Cloud-neutral provider seam (embedder, vector store, inference, identity)
    connectors.py     Connector SDK (upload + 5 production-stub connectors)
    registry.py       Domain registry — reads config/domains/*.yaml
    governance.py      PII redaction, egress/DLP gate, append-only audit log
    rag.py            Hybrid retrieval (BM25 + vector, RRF), reranking, citations
    observability.py  Prometheus metrics, FinOps cost attribution, feedback loop
    evals.py          RAG quality evals — recall@k, faithfulness (CI-gated)
config/
  domains/       Department registry — one YAML per domain (copy _blueprint.yaml to add one)
  eval/          Labelled question set for the CI recall@k gate
frontend/
  index.html        Browser chat UI (learning-phase app)
  enterprise.html   CortexIQ Enterprise UI — identity switcher, domain list, audit/FinOps panels
deploy/
  helm/cortexiq  Kubernetes deployment chart — autoscaling, vault-backed secrets, ConfigMap domains
docs/
  inference_concepts.md   KV cache, batching, quantization — Phase 1 reference + first test doc
  vllm_overview.md        vLLM architecture and serving concepts
  demo-runbook.md         Stakeholder demo script for CortexIQ Enterprise
notebooks/
  vllm_benchmark.ipynb    Colab: throughput benchmarks, quantization comparison
scripts/
  seed_demo.py       Seeds demo content for CortexIQ Enterprise
tests/               75+ tests — unit, integration, API-contract, ACL regression, evals
.github/workflows/
  ci.yml             Lint + full test suite, entirely offline
```
