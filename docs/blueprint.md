# Incident & Bug-Triage Platform — Blueprint

## 1. Goal & Non-Goals

**Goal**
- **Batch Triage Pipeline (LangGraph):** Ingest bug reports/stack traces against an indexed target repository, retrieve & prune relevant code context via RAG, and emit typed JSON root-cause briefs (`suspect_files`, `root_cause`, `suggested_fix`, `confidence`).
- **Real-Time Debugging Copilot (FastAPI SSE):** Stream interactive follow-up answers grounded in a triaged incident's state and retrieved source files.
- **Cost / Latency / Accuracy Eval Harness:** Benchmark prompt strategies (zero-shot vs. CoT vs. few-shot + context pruning) and cross-provider routing across 15 reproducible bugs with ground-truth file localization (`Hit@1`/`Hit@3`, latency, token cost).

**Non-Goals**
- No live GitHub/PagerDuty OAuth webhooks or production cloud deployment (local Docker Compose + K8s manifests only).
- No autonomous code execution or auto-PR merging against untrusted repos.
- No heavy frontend SPA (FastAPI OpenAPI + lightweight CLI/SSE client only).

---

## 2. System Map

```mermaid
flowchart TD
    In["Bug Batch (JSON) / Live Engineer Query"] --> API["FastAPI App (REST + SSE)"]
    API --> Batch["Batch Triage Graph (LangGraph)"]
    API --> Chat["Interactive Copilot Graph (LangGraph)"]
    Batch <--> RAG["Codebase Indexer & Hybrid Retriever (AST Chunks + Vector/BM25)"]
    Chat <--> RAG
    Batch --> Store[("SQLite Incident & Trace Store")]
    Chat <--> Store
    Batch --> Router["Typed LLMRouter (Retry, Token Budget, Circuit Breaker)"]
    Chat --> Router
    Router --> Groq["OpenAICompatibleProvider (Groq Llama-3.3: Fast Triage / Prune / Failover)"]
    Router --> Gemini["GeminiProvider (Gemini Flash/Pro: Deep Multi-File Synthesis & Embeddings)"]
    Eval["Eval Runner (15 Ground-Truth Bugs)"] --> Batch
```

---

## 3. Execution Flow

```mermaid
sequenceDiagram
    participant U as Engineer / Eval CLI
    participant API as FastAPI
    participant G as LangGraph Triage
    participant R as Hybrid Code RAG
    participant M as LLMRouter (Groq + Gemini)
    participant DB as SQLite Store

    U->>API: POST /incidents/batch (bug report + stack trace)
    API->>G: Invoke StateGraph
    G->>M: 1. Extract symbols/queries (Groq fast tier)
    G->>R: 2. Retrieve top-K AST chunks
    G->>M: 3. Prune irrelevant chunks under token budget (Groq fast tier)
    G->>M: 4. Synthesize structured RootCauseBrief (Gemini reasoning tier, Groq failover)
    G->>DB: Persist brief + token/latency telemetry
    API-->>U: Incident ID + RootCauseBrief JSON
    U->>API: POST /incidents/{id}/chat (SSE stream)
    API->>G: Load incident context + retrieve targeted code
    G->>M: Stream grounded response
    API-->>U: SSE token stream + citations
```

---

## 4. Locked Key Decisions

| Decision | Why | Do Not Silently Override |
| :--- | :--- | :--- |
| **Task-Split Multi-Provider Routing (`google-genai` + `openai` SDK via Groq)** | Gives each provider a real job: Groq (~500+ tok/s) handles query extraction, context pruning, and RPM failover; Gemini handles large-context multi-file synthesis & embeddings. Also enables genuine cross-vendor eval benchmarks at $0. | Do not add unused wrapper classes or mock-only providers just for resume keywords. |
| **AST-Aware Chunking + Hybrid Search (BM25 + Vector)** | Bug reports contain exact identifiers/line traces (needs lexical BM25) *and* symptom descriptions (needs embeddings). Plain fixed-size character splitting breaks functions in half. | Do not fall back to naive fixed-character chunking for Python source files. |
| **Strict Typed OOP Core (`pydantic` + `abc.ABC` + `mypy` + `pytest`)** | Directly proves modular Python engineering and enables deterministic unit tests without burning live API quota in CI. | Do not pass untyped `dict` blobs across provider or service boundaries. |
| **Objective Ground-Truth Eval Dataset (15 real bugs)** | Measuring `Hit@1`/`Hit@3` against known buggy files/functions produces defensible resume metrics without subjective grading. | Do not rely solely on "vibe checks" or self-grading by the same model. |

---

## 5. Milestone Checklist (Hybrid Learn Mode)

- [ ] **Milestone 1 — Typed LLM Backbone:** `LLMProvider` ABC + `LLMRouter` tier routing, failover & token accounting (`pytest` + `mypy --strict`).
- [ ] **Milestone 2 — Codebase RAG:** Python AST chunker + Hybrid (BM25 + Vector) retrieval scoring & token-budget context pruner.
- [ ] **Milestone 3 — LangGraph Batch Triage:** `StateGraph` nodes, conditional edges, structured `RootCauseBrief` synthesis + SQLite store.
- [ ] **Milestone 4 — Live FastAPI Copilot:** REST + streaming SSE debugging endpoints & dependency injection.
- [ ] **Milestone 5 — Evals & Packaging:** Prompt strategy benchmark across 15 ground-truth bugs + Docker Compose & K8s manifests.

