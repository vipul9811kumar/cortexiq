# CortexIQ Enterprise — stakeholder demo runbook

Audience: this is the script for the first walkthrough with stakeholders (per the build spec's success
criterion #1 — "a very professional demo... for stakeholder acceptance"). It's written so someone who
didn't build the system could present it. ~15-20 minutes end to end.

The core idea to land: **every "enterprise" claim in this demo is something you can click on, not a
slide.** ACL enforcement, PII redaction, audit trail, cost attribution, and the cloud-portability seam
are all live in the running app — nothing here is mocked for the demo.

---

## Before the room

1. **Reset to a clean state:**
   ```bash
   make demo-reset
   ```
2. **Start the app** (fully offline — no API key needed, zero network dependency):
   ```bash
   make serve-enterprise
   ```
   Or, to demo it containerized (closer to how it'll actually run):
   ```bash
   make serve-enterprise-docker
   ```
3. **Seed the two upload-based departments** in a second terminal:
   ```bash
   make demo-seed
   ```
   This ingests the engineering docs and an HR handbook excerpt (with a deliberate email + phone
   number in it — that's for the PII beat). `legal` is left empty on purpose; see Beat 6.
4. **Open the app**: `http://localhost:8100` (or `:8100` however you've port-forwarded it).
5. Have a second browser tab ready on `http://localhost:9091` (Prometheus, enterprise stack) and
   `http://localhost:3001` (Grafana) if you're running `serve-enterprise-docker` and want Beat 7 live.
6. Know the four demo identities (switchable live in the sidebar — no separate logins needed):

   | Identity | Groups | Represents |
   |---|---|---|
   | Alice | `eng-team` | An engineer, in one department |
   | Bob | `hr-team` | HR, a different department, more sensitive data |
   | Carol | `legal-team` | Legal, a third department, no upload connector |
   | Priya | `leadership` | Cross-department + governance/ops visibility |

---

## The narrative arc

Frame it once, up front, then let the product carry it:

> "This isn't a chatbot over one pile of documents. It's a knowledge mesh — every department owns
> its own data, controls who can see it, and none of that has to be re-built when we add the next
> department or move to a different cloud. I'm going to show you five things, and every one of them
> is the actual system running, not a mockup."

### Beat 1 — The provider seam (30 sec, sets up everything else)

Point at the sidebar's **Active providers** panel.

> "Every external dependency — the embedding model, the vector database, the LLM, the identity
> provider — sits behind an interface. Right now we're running the fully offline configuration:
> no API key, no cloud dependency, so I can demo this on a plane. In production, each of these
> becomes one environment variable — Azure OpenAI instead of a template model, pgvector instead of
> local storage, Entra ID instead of a dev header. Same code, same governance, different cloud."

### Beat 2 — Departments own their data (2 min)

As **Alice** (default identity), point at the sidebar domain list.

> "Alice is in Engineering. Notice HR and Legal are visibly greyed out — she can see they exist, but
> she can't open them. That's not a UI restriction, it's enforced server-side."

Ask a question scoped to Engineering: *"What is PagedAttention?"* — show the streamed answer with a
citation chip.

> "Every claim is traced to a source chunk — no citation, no claim, that's a hard rule in the
> prompt. Click the citation and you'd get a deep link back to the source document."

### Beat 3 — The ACL boundary, live (2 min — this is the moment that lands "enterprise")

Still as Alice, ask the *same style of question but aimed at HR*: try switching scope to `hr` in the
sidebar — it's locked, so instead ask an **unscoped** question that would match HR content if it
leaked: *"how many weeks of parental leave do employees get"*.

> "She's asking without naming a department — the system fans out across everything *she* can see,
> which is just Engineering. And notice what happens: it doesn't bluff. There's nothing about
> parental leave in Engineering's documents, so it says so — no citations, no forced answer out of
> whatever's the least-bad match. The answer to this exact question exists in the HR data right now;
> Alice's access simply doesn't reach it."

Switch identity to **Bob** (top-left dropdown — instant, no login flow) and ask the identical
question.

> "Same question, different department. Bob gets the real answer, correctly cited to the HR
> handbook. Nothing about the question changed — only who's asking."

### Beat 4 — Governance: PII redaction + audit trail (2-3 min)

Point at Bob's answer.

> "Notice the contact info in that answer — it's redacted. That happened at ingest time, before the
> document was ever embedded or stored. Raw PII never enters the vector database."

Switch identity to **Priya** (leadership) and open **Audit log** in the sidebar.

> "Every question, every set of sources, every egress decision is logged — who asked, what they
> asked, which sources were used, and whether anything would have left our perimeter. This view
> itself is access-controlled — only leadership can see it."

(Optional, if you want to show the egress gate specifically rather than just describe it: switch
`INFERENCE_PROVIDER=groq` with a real key before the demo, ask a question, and point at the audit
entry's `egress.tier: public` + `redactions_applied` — otherwise the private/offline tier's audit
entries already show `tier: private, allowed: true` correctly.)

### Beat 5 — Adding a department costs zero code (2 min)

Point at the `legal` department in the sidebar — visible, confidential, but sourced from Confluence
instead of file upload.

> "Legal was added by dropping one YAML file into a config folder — no code change, no redeploy."

As **Carol** (legal-team), select Legal and click **Sync from Confluence**.

> "This is a connector we haven't built the credentials for yet — and I want to show you *that*,
> not hide it. Watch what happens."

It returns a clean, actionable failure — not a crash, not a silent no-op:

> "That's the real failure mode: a specific 501 telling you exactly what config and API call are
> needed. The seam is real; only the Confluence-side implementation is pending. Same story for
> SharePoint, Slack, GitHub, Salesforce — the SDK is there, five connectors are stubbed exactly like
> this, and 'upload' is the one that's fully wired today."

### Beat 6 — Observability & FinOps (2 min, skip if short on time)

Still as Priya, open **FinOps**.

> "Every query is attributed to the department that asked it, with an estimated cost. Right now
> we're on the free offline tier so it's $0 — the moment we point this at a paid model, this number
> becomes real, per-department chargeback."

If running the Docker stack, flip to the Grafana tab: TTFT, tokens/sec, per-department query volume,
egress decisions — all live from the same `/metrics` endpoint Kubernetes would scrape in production.

### Beat 7 — Quality gate + production path (2 min, closing)

> "None of this ships on faith. Every PR runs a CI suite that includes a non-negotiable regression
> test proving no user can retrieve a chunk outside their entitlements, plus a retrieval-quality
> eval gate — recall@k against a labelled question set, checked automatically."

If you want to show it: `make test` (75+ tests, ~1 second, all offline) or point at
`.github/workflows/ci.yml`.

> "And the production path is already drafted, not hand-waved — a Helm chart with autoscaling,
> secrets from a vault, not the chart; domain configs from a ConfigMap, not baked into the image.
> It even knows its own sharp edges: if you configure it unsafely — say, multiple replicas with the
> local-disk vector store we're demoing on — the deploy output warns you explicitly, before you find
> out the hard way in production."

---

## Close: the ask

This demo proves the architecture and the governance model work end to end. What's left is what the
spec's Freeze List already calls out — these are business decisions, not engineering ones:

- Two real pilot departments + named data owners (we used Engineering/HR/Legal as stand-ins)
- Public-LLM egress policy — which data classes, if any, may reach an external model
- Vector store + identity provider selection for the real environment (pgvector vs. Qdrant, Entra vs.
  Okta) — both are a config change away, but someone has to pick
- Partner-cloud credit sponsor, since that's what the ROI model assumes

Everything downstream of those four decisions is a provider swap, not a rebuild.

---

## Appendix: what's real vs. stubbed today

Be ready for this question — answer it directly, it builds more trust than dodging it:

| Layer | Real today | Stubbed (seam exists, implementation doesn't) |
|---|---|---|
| Embedding / inference / vector store / identity | Local/offline variants; vLLM client is functional against any OpenAI-compatible endpoint | Azure/Bedrock/Vertex/pgvector/Qdrant/Milvus/OIDC — one class each, raises a clear `NotImplementedError` |
| Connectors | File upload | Confluence, SharePoint, Slack, GitHub, Salesforce |
| Retrieval | Hybrid (BM25 + vector, fused, reranked) | Cross-encoder reranker exists but defaults to a lexical fallback offline |
| Governance | PII redaction, ACL enforcement, egress gate, audit log | Audit log is append-only, not yet backed by real WORM storage |
| Quality | CI-gated recall@k + ACL regression suite | LLM-as-judge faithfulness scoring is wired but not in the CI gate (needs a funded model) |
| Deployment | Docker Compose (day-to-day), Helm chart (lint/template-validated) | Helm chart not yet applied to a live cluster |

## Troubleshooting

- **Blank/locked domain list**: confirm `make demo-seed` ran against the *same* running instance —
  if you restarted the server after seeding, the in-memory store (offline mode) is empty again; use
  `VECTOR_STORE_PROVIDER=chroma` (the default) for persistence across restarts, or just re-seed.
- **"No documents ingested yet" on a scoped question**: that department really is empty — either
  seed it or pick one that isn't (`legal` is empty by design, see Beat 5).
- **"I don't have information about that..." on a scoped question**: different from the above — the
  department has content, it's just not relevant to what was asked (the relevance floor at work, see
  Beat 3). Ask something the seeded docs actually cover, or check `config/eval/qa_set.yaml` for
  known-good questions.
- **Ops panel stuck on a 403 after switching identity**: expected — it re-checks entitlement live;
  switch to Priya or pick a department instead.
