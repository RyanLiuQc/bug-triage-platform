# Bug Triage Platform

An AI-assisted incident and bug-triage backend for Python codebases combining **offline batch root-cause analysis**, a **real-time streaming debugging copilot**, and **objective cost-vs-accuracy evaluation**.

## Architecture

```text
[Target Repo .py] ──► AST Chunker ──► Dual Index (BM25 + Vector)
                                               │
[Bug Batch JSON] ──► FastAPI / CLI ──► LangGraph Batch Triage (5 Nodes + Conditional Short-Circuit)
                                          │ 1. extract_query (FAST)
                                          │ 2. retrieve (Hybrid RRF)
                                          │ 3. prune (FAST JSON filter + Token Budget)
                                          │ 4. synthesize (REASONING -> RootCauseBrief JSON)
                                          ▼
                                   SQLite IncidentStore
                                          │
[Engineer Chat]  ◄── FastAPI SSE ─────────┴──► LLMRouter (Groq + Gemini, 429/5xx Failover & Telemetry)
```

## Key Features

- **Typed OOP Multi-Provider LLM Router:** Strict `LLMProvider` ABC (`abc.ABC`, Pydantic v2, `mypy --strict`) routing `FAST` tasks (query extraction, context pruning) to Groq (`openai` SDK) and `REASONING` tasks (root-cause synthesis, live chat) to Google Gemini (`google-genai` SDK), with automatic `429`/`5xx` failover, stream-safety guards, and cumulative token accounting.
- **AST-Aware Hybrid RAG & Context Pruning:** Parses Python repositories along function/method/class boundaries via stdlib `ast`, fuses BM25 + dense vector rankings with **Reciprocal Rank Fusion (RRF)**, and prunes noisy chunks under a strict token budget with deterministic fallback on provider outages.
- **LangGraph Batch Triage Workflow:** 5-node `StateGraph` with a conditional edge that short-circuits zero-retrieval cases to prevent hallucinations, persisting structured `RootCauseBrief` outputs and code evidence to SQLite.
- **Real-Time FastAPI Copilot (REST + SSE):** Exposes `/health`, `/incidents/batch`, `/incidents/{id}`, and `/incidents/{id}/chat` streaming live grounded debugging responses and file citations via Server-Sent Events (`text/event-stream`).
- **15-Bug Ground-Truth Eval Harness & Packaging:** Benchmarks `zero_shot`, Chain-of-Thought (`cot`), and `few_shot` prompt strategies against a 10-file sample Python service with 15 planted production bugs, packaged with Docker Compose and Kubernetes manifests (`k8s/`).

## Benchmark Results (15 Ground-Truth Bugs)

Evaluated live across `benchmarks/sample_repo/` + `benchmarks/bugs_15.json` using **Groq (`openai/gpt-oss-20b`, `FAST`)** + **Gemini (`gemini-3.5-flash-lite`, `REASONING`)** with automatic router failover:

| Strategy | Cases | LLM OK | Hit@1 | Hit@3 | Avg Tokens/Bug | Avg Latency (ms) | Live Failovers |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `zero_shot` | 15 | 15/15 | 100.0% | 100.0% | 1303.6 | 10387.3 | 2 |
| `cot` | 15 | 14/15 | 100.0% | 100.0% | 1282.9 | 10840.7 | 10 |
| `few_shot` | 15 | 13/15 | 100.0% | 100.0% | 1088.8 | 6967.8 | 27 |

> **Observability & methodology notes:**
> - Across all 45 live benchmark runs (`135` LLM calls), `LLMRouter` absorbed **39 live upstream `429` rate-limit failovers** between Groq and Gemini without failing a single pipeline run. On the 3 cases (`1` `cot`, `2` `few_shot`) where both free-tier providers throttled simultaneously, `TriagePipeline` degraded gracefully to deterministic Hybrid AST RAG localization.
> - `few_shot`'s lower average latency and token count vs. `zero_shot` is an artifact of its `27` failovers onto faster Groq and `2` dual-provider throttles (`13/15` LLM OK), not a smaller prompt.
> - `benchmarks/bugs_15.json` is a controlled 10-file suite containing realistic stack traces/symbols, and `run_eval.py` / `server.py` default to `HashEmbedder` for zero-cost reproducibility (`GeminiEmbedder` is implemented behind the same `Embedder` ABC in `src/triage/rag/index.py` for semantic-heavy repos without stack traces).

## Getting Started

### 1. Install Dependencies

```bash
uv sync
```

### 2. Configure API Keys

```bash
cp .env.example .env
# Set GEMINI_API_KEY and (optionally) GROQ_API_KEY
```

### 3. Run Unit/Integration Tests & Strict Type Checks

All 26 tests use deterministic fake providers and run offline in `<1s`:

```bash
.venv/bin/pytest -v
.venv/bin/mypy src tests
```

### 4. Run the Eval Benchmark

```bash
# Offline deterministic dry-run
.venv/bin/python scripts/run_eval.py --mock

# Live Gemini + Groq benchmark (use --delay to stay within free-tier RPM)
.venv/bin/python scripts/run_eval.py --delay 2.0
```

### 5. Run the FastAPI Server & SSE Chat Client

```bash
# Local uvicorn
.venv/bin/uvicorn triage.api.server:build_live_app --factory --reload

# Or via Docker Compose
docker compose up --build

# Stream a live debugging question against a persisted incident
.venv/bin/python scripts/chat_client.py --incident BUG-01 --question "Why did charge_card allow duplicate billing?"
```

### 6. Kubernetes Deployment Manifests

Production-style manifests with ConfigMap, Secrets references, resource limits, and `/health` readiness/liveness probes live in `k8s/`:

```bash
kubectl apply -f k8s/
```
