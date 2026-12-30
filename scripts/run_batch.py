"""Batch CLI runner for Milestone 3: index a repo, triage a JSON bug batch, and persist to SQLite.

Usage:
    .venv/bin/python scripts/run_batch.py --repo ./src --bugs bugs.json --db triage.db
"""

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from triage.graph.models import BugReport
from triage.graph.store import IncidentStore
from triage.graph.triage_graph import TriagePipeline
from triage.llm.providers import GeminiProvider, OpenAICompatibleProvider
from triage.llm.router import LLMRouter
from triage.rag.chunker import chunk_repository
from triage.rag.index import CodeIndex, HashEmbedder
from triage.rag.pruner import ContextPruner
from triage.rag.retriever import HybridRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LangGraph batch incident triage.")
    parser.add_argument("--repo", type=Path, required=True, help="Target Python repository root.")
    parser.add_argument("--bugs", type=Path, required=True, help="JSON file containing a list of BugReports.")
    parser.add_argument("--db", type=Path, default=Path("triage.db"), help="SQLite output path.")
    args = parser.parse_args()

    load_dotenv()
    gemini = GeminiProvider()
    fast = OpenAICompatibleProvider() if os.getenv("GROQ_API_KEY") else gemini
    router = LLMRouter(fast_provider=fast, reasoning_provider=gemini)

    chunks = chunk_repository(args.repo)
    index = CodeIndex(chunks, embedder=HashEmbedder())
    retriever = HybridRetriever(index=index)
    pruner = ContextPruner(router=router)
    pipeline = TriagePipeline(router=router, retriever=retriever, pruner=pruner)  # type: ignore[call-arg]
    store = IncidentStore(args.db)

    raw_bugs = json.loads(args.bugs.read_text(encoding="utf-8"))
    bugs = [BugReport.model_validate(item) for item in raw_bugs]

    for bug in bugs:
        brief = pipeline.run(bug)  # type: ignore[attr-defined]
        evidence = [c for c in chunks if c.chunk_id in set(brief.evidence_chunk_ids)]
        store.save(bug, brief, evidence)
        print(f"[{bug.incident_id}] conf={brief.confidence:.2f} suspects={brief.suspect_files}")

    print("Router metrics:", router.get_metrics().model_dump())


if __name__ == "__main__":
    main()