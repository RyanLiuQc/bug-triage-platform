"""Contract and unit tests for Milestone 3: IncidentStore and LangGraph TriagePipeline."""

from collections.abc import Iterator
import json
from pathlib import Path

from triage.graph.models import BugReport, RootCauseBrief
from triage.graph.store import IncidentStore
from triage.graph.triage_graph import TriagePipeline
from triage.llm.base import LLMProvider
from triage.llm.models import LLMRequest, LLMResponse, TokenUsage
from triage.llm.router import LLMRouter
from triage.rag.index import CodeIndex, HashEmbedder
from triage.rag.models import CodeChunk
from triage.rag.pruner import ContextPruner
from triage.rag.retriever import HybridRetriever


class SequenceProvider(LLMProvider):
    """Fake provider that returns scripted replies in sequence for multi-node graph tests."""

    def __init__(self, name: str, replies: list[str]) -> None:
        self._name = name
        self._replies = list(replies)
        self.requests: list[LLMRequest] = []

    @property
    def provider_name(self) -> str:
        return self._name

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        reply = self._replies.pop(0) if self._replies else "{}"
        return LLMResponse(
            content=reply,
            provider_name=self._name,
            model_name=f"{self._name}-mock",
            usage=TokenUsage(prompt_tokens=40, completion_tokens=15),
        )

    def stream(self, request: LLMRequest) -> Iterator[str]:
        yield self.generate(request).content


def _sample_repo_chunks() -> list[CodeChunk]:
    return [
        CodeChunk(
            chunk_id="payments/processor.py::charge_card",
            file_path="payments/processor.py",
            symbol_name="charge_card",
            start_line=10,
            end_line=28,
            source=(
                "def charge_card(order_id: str, amount: int) -> str:\n"
                "    # BUG: no idempotency key check before calling stripe\n"
                "    return stripe.charge(order_id, amount)\n"
            ),
        ),
        CodeChunk(
            chunk_id="utils/formatters.py::format_currency",
            file_path="utils/formatters.py",
            symbol_name="format_currency",
            start_line=1,
            end_line=6,
            source="def format_currency(cents: int) -> str:\n    return f'${cents / 100:.2f}'\n",
        ),
    ]


def test_incident_store_round_trip(tmp_path: Path) -> None:
    store = IncidentStore(tmp_path / "triage.db")
    bug = BugReport(
        incident_id="INC-001",
        title="Double charge on retry",
        description="Customers billed twice when clicking pay twice.",
    )
    brief = RootCauseBrief(
        incident_id="INC-001",
        suspect_files=["payments/processor.py"],
        root_cause="Missing idempotency key check in charge_card.",
        suggested_fix="Deduplicate by order_id inside a transaction.",
        confidence=0.9,
        evidence_chunk_ids=["payments/processor.py::charge_card"],
    )
    chunks = [_sample_repo_chunks()[0]]

    store.save(bug, brief, chunks)
    loaded = store.get("INC-001")
    assert loaded is not None
    loaded_bug, loaded_brief, loaded_chunks = loaded
    assert loaded_bug == bug
    assert loaded_brief == brief
    assert [c.chunk_id for c in loaded_chunks] == ["payments/processor.py::charge_card"]
    assert store.list_ids() == ["INC-001"]


def test_triage_pipeline_end_to_end_happy_path() -> None:
    chunks = _sample_repo_chunks()
    index = CodeIndex(chunks, embedder=HashEmbedder())
    retriever = HybridRetriever(index=index)

    # FAST handles: (1) extract_query, (2) ContextPruner relevance filter
    fast = SequenceProvider(
        name="groq",
        replies=[
            "charge_card idempotency stripe double charge",
            json.dumps({"relevant_ids": ["payments/processor.py::charge_card"]}),
        ],
    )
    # REASONING handles: (3) synthesize RootCauseBrief JSON
    reasoning = SequenceProvider(
        name="gemini",
        replies=[
            json.dumps(
                {
                    "suspect_files": ["payments/processor.py"],
                    "root_cause": "charge_card lacks an idempotency key guard.",
                    "suggested_fix": "Check existing payment intent by order_id before charging.",
                    "confidence": 0.92,
                }
            )
        ],
    )
    router = LLMRouter(fast_provider=fast, reasoning_provider=reasoning)
    pruner = ContextPruner(router=router)
    pipeline = TriagePipeline(router=router, retriever=retriever, pruner=pruner)

    bug = BugReport(
        incident_id="INC-101",
        title="Duplicate Stripe charge",
        description="Clicking Pay twice charges the customer card twice.",
        stack_trace="payments/processor.py in charge_card",
    )
    brief = pipeline.run(bug, top_k=2, token_budget=600)

    assert brief.incident_id == "INC-101"
    assert brief.suspect_files == ["payments/processor.py"]
    assert brief.confidence == 0.92
    assert "payments/processor.py::charge_card" in brief.evidence_chunk_ids
    # Verify tier separation: FAST called twice (extract + prune), REASONING once (synthesize)
    assert router.get_metrics().calls_by_provider == {"groq": 2, "gemini": 1}


def test_triage_pipeline_short_circuits_when_zero_chunks_retrieved() -> None:
    chunks = _sample_repo_chunks()
    index = CodeIndex(chunks, embedder=HashEmbedder())
    retriever = HybridRetriever(index=index)

    # Empty query forces retriever.retrieve("", ...) -> []
    fast = SequenceProvider(name="groq", replies=["   "])
    reasoning = SequenceProvider(name="gemini", replies=["should never be called"])
    router = LLMRouter(fast_provider=fast, reasoning_provider=reasoning)
    pruner = ContextPruner(router=router)
    pipeline = TriagePipeline(router=router, retriever=retriever, pruner=pruner)

    bug = BugReport(
        incident_id="INC-404",
        title="Mystery outage",
        description="Something unknown broke.",
    )
    brief = pipeline.run(bug, top_k=0)

    assert brief.incident_id == "INC-404"
    assert brief.confidence == 0.0
    assert brief.suspect_files == []
    assert brief.evidence_chunk_ids == []
    # Conditional edge must skip REASONING completely to prevent hallucinations
    assert len(reasoning.requests) == 0


def test_triage_pipeline_handles_malformed_synthesis_json_gracefully() -> None:
    chunks = _sample_repo_chunks()
    index = CodeIndex(chunks, embedder=HashEmbedder())
    retriever = HybridRetriever(index=index)

    fast = SequenceProvider(
        name="groq",
        replies=[
            "charge_card stripe",
            json.dumps({"relevant_ids": ["payments/processor.py::charge_card"]}),
        ],
    )
    reasoning = SequenceProvider(name="gemini", replies=["NOT VALID JSON RESPONSE"])
    router = LLMRouter(fast_provider=fast, reasoning_provider=reasoning)
    pruner = ContextPruner(router=router)
    pipeline = TriagePipeline(router=router, retriever=retriever, pruner=pruner)

    bug = BugReport(
        incident_id="INC-500",
        title="Double charge",
        description="charge_card billed twice",
    )
    brief = pipeline.run(bug)

    assert brief.incident_id == "INC-500"
    assert "payments/processor.py" in brief.suspect_files
    assert 0.0 <= brief.confidence <= 0.5
    assert "payments/processor.py::charge_card" in brief.evidence_chunk_ids
