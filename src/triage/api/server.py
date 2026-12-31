"""Production ASGI entrypoint for uvicorn, Docker Compose, and Kubernetes."""

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI

from triage.api.app import create_app
from triage.graph.store import IncidentStore
from triage.graph.triage_graph import TriagePipeline
from triage.llm.providers import GeminiProvider, OpenAICompatibleProvider
from triage.llm.router import LLMRouter
from triage.rag.chunker import chunk_repository
from triage.rag.index import CodeIndex, HashEmbedder
from triage.rag.pruner import ContextPruner
from triage.rag.retriever import HybridRetriever


def build_live_app() -> FastAPI:
    """Wire live providers, indexed repository, and SQLite store from environment variables."""
    load_dotenv()
    repo_path = Path(os.getenv("TRIAGE_REPO_PATH", "benchmarks/sample_repo"))
    db_path = Path(os.getenv("TRIAGE_DB_PATH", "data/triage.db"))
    db_path.parent.mkdir(parents=True, exist_ok=True)

    gemini = GeminiProvider()
    fast = OpenAICompatibleProvider() if os.getenv("GROQ_API_KEY") else gemini
    router = LLMRouter(fast_provider=fast, reasoning_provider=gemini)

    chunks = chunk_repository(repo_path)
    index = CodeIndex(chunks, embedder=HashEmbedder())
    retriever = HybridRetriever(index=index)
    pruner = ContextPruner(router=router)
    pipeline = TriagePipeline(router=router, retriever=retriever, pruner=pruner)
    store = IncidentStore(db_path)

    return create_app(pipeline=pipeline, store=store, router=router, retriever=retriever)
