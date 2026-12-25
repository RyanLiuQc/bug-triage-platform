# Bug Triage Platform

An AI-assisted incident and bug-triage backend for Python codebases combining **offline batch root-cause analysis**, a **real-time streaming debugging copilot**, and **cost-vs-accuracy evaluation**.

## What It Does

- **Codebase Indexing & Hybrid RAG:** Parses target Python repositories along AST (function/class) boundaries and pairs lexical search (BM25 for exact stack-trace identifiers) with semantic vector retrieval.
- **Batch Triage Pipeline (LangGraph):** Processes batches of bug reports and crash traces, prunes retrieved code chunks under a token budget, and produces structured root-cause briefs (`suspect_files`, `root_cause`, `suggested_fix`, `confidence`).
- **Interactive Debugging Copilot (FastAPI + SSE):** Exposes REST and Server-Sent Events (SSE) endpoints so engineers can ask live follow-up questions grounded in a triaged incident and cited source files.
- **Multi-Provider LLM Routing & Telemetry:** Routes high-throughput extraction/pruning tasks and deep multi-file synthesis across typed `LLMProvider` adapters (Google Gemini via `google-genai` and Groq/OpenAI-compatible endpoints via `openai`), with automatic `429`/`5xx` failover and cumulative token accounting.
- **Benchmarking Harness:** Evaluates file-localization accuracy (`Hit@1` / `Hit@3`), latency, and token cost across prompt strategies and routing configurations.

## Getting Started

### Prerequisites

- Python `3.11+` (tested on `3.12`)
- [`uv`](https://docs.astral.sh/uv/) package manager
- A **Gemini API key** (`GEMINI_API_KEY`) and optionally a **Groq API key** (`GROQ_API_KEY`)

### 1. Install Dependencies

```bash
uv sync
```

### 2. Configure Environment Variables

Copy the example environment file and add your API key(s):

```bash
cp .env.example .env
```

```dotenv
GEMINI_API_KEY=your_gemini_api_key_here
GROQ_API_KEY=your_groq_api_key_here
```

### 3. Run Tests & Type Checks

Unit tests use deterministic fake providers and require no live API keys:

```bash
.venv/bin/pytest -v
.venv/bin/mypy src tests
```

### 4. Run Live LLM Router Smoke Check (Optional)

Once `.env` (or your shell environment) has `GEMINI_API_KEY` set:

```bash
.venv/bin/python scripts/smoke_llm.py
```
