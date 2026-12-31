"""Integration tests for Milestone 4: FastAPI REST endpoints and SSE streaming copilot."""

from collections.abc import Iterator
import json
from pathlib import Path

from fastapi.testclient import TestClient

from triage.api.app import create_app
from triage.graph.store import IncidentStore
from triage.graph.triage_graph import TriagePipeline
from triage.llm.base import LLMProvider
from triage.llm.models import LLMRequest, LLMResponse, TokenUsage
from triage.llm.router import LLMRouter
from triage.rag.index import CodeIndex, HashEmbedder
from triage.rag.models import CodeChunk
from triage.rag.pruner import ContextPruner
from triage.rag.retriever import HybridRetriever


class FakeCopilotProvider(LLMProvider):
    """Fake provider supporting both batch generate() replies and chat stream() chunks."""

    def __init__(
        self,
        name: str,
        replies: list[str] | None = None,
        stream_chunks: list[str] | None = None,
    ) -> None:
        self._name = name
        self._replies = list(replies or [])
        self._stream_chunks = list(stream_chunks or ["The ", "root ", "cause ", "is ", "a missing lock."])

    @property
    def provider_name(self) -> str:
        return self._name

    def generate(self, request: LLMRequest) -> LLMResponse:
        content = self._replies.pop(0) if self._replies else "{}"
        return LLMResponse(
            content=content,
            provider_name=self._name,
            model_name=f"{self._name}-mock",
            usage=TokenUsage(prompt_tokens=30, completion_tokens=12),
        )

    def stream(self, request: LLMRequest) -> Iterator[str]:
        yield from self._stream_chunks


def _build_test_client(tmp_path: Path) -> TestClient:
    chunks = [
        CodeChunk(
            chunk_id="payments/processor.py::charge_card",
            file_path="payments/processor.py",
            symbol_name="charge_card",
            start_line=10,
            end_line=25,
            source="def charge_card(order_id: str, amount: int) -> str:\n    return stripe.charge(order_id, amount)\n",
        ),
        CodeChunk(
            chunk_id="orders/locks.py::acquire_lock",
            file_path="orders/locks.py",
            symbol_name="acquire_lock",
            start_line=1,
            end_line=10,
            source="def acquire_lock(order_id: str) -> bool:\n    return True\n",
        ),
    ]
    index = CodeIndex(chunks, embedder=HashEmbedder())
    retriever = HybridRetriever(index=index)

    fast = FakeCopilotProvider(
        name="groq",
        replies=[
            "charge_card stripe duplicate",
            json.dumps({"relevant_ids": ["payments/processor.py::charge_card"]}),
        ],
    )
    reasoning = FakeCopilotProvider(
        name="gemini",
        replies=[
            json.dumps(
                {
                    "suspect_files": ["payments/processor.py"],
                    "root_cause": "Missing idempotency check in charge_card.",
                    "suggested_fix": "Guard charge_card with an order_id lock.",
                    "confidence": 0.91,
                }
            )
        ],
        stream_chunks=["Because ", "acquire_lock ", "is not called inside charge_card."],
    )
    router = LLMRouter(fast_provider=fast, reasoning_provider=reasoning)
    pruner = ContextPruner(router=router)
    pipeline = TriagePipeline(router=router, retriever=retriever, pruner=pruner)
    store = IncidentStore(tmp_path / "api_test.db")

    app = create_app(pipeline=pipeline, store=store, router=router, retriever=retriever)
    return TestClient(app)


def test_health_endpoint(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "incident_count": 0}


def test_batch_triage_and_get_incident_detail(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    batch_resp = client.post(
        "/incidents/batch",
        json={
            "bugs": [
                {
                    "incident_id": "INC-201",
                    "title": "Double charge on retry",
                    "description": "charge_card bills customers twice.",
                }
            ]
        },
    )
    assert batch_resp.status_code == 200
    body = batch_resp.json()
    assert len(body["briefs"]) == 1
    assert body["briefs"][0]["incident_id"] == "INC-201"
    assert body["briefs"][0]["suspect_files"] == ["payments/processor.py"]
    assert body["metrics"]["calls_by_provider"] == {"groq": 2, "gemini": 1}

    # Verify GET /incidents/{id} loads persisted bug + brief + evidence from SQLite
    detail_resp = client.get("/incidents/INC-201")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["bug"]["incident_id"] == "INC-201"
    assert detail["brief"]["confidence"] == 0.91
    assert detail["evidence_chunks"][0]["chunk_id"] == "payments/processor.py::charge_card"

    # Health count should now reflect 1 saved incident
    assert client.get("/health").json()["incident_count"] == 1


def test_get_missing_incident_returns_404(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    resp = client.get("/incidents/DOES-NOT-EXIST")
    assert resp.status_code == 404


def test_chat_sse_streams_tokens_and_citations(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    client.post(
        "/incidents/batch",
        json={
            "bugs": [
                {
                    "incident_id": "INC-202",
                    "title": "Double charge",
                    "description": "charge_card billed twice",
                }
            ]
        },
    )

    with client.stream(
        "POST",
        "/incidents/INC-202/chat",
        json={"question": "Why didn't acquire_lock stop the duplicate charge?"},
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        events = [
            json.loads(line.removeprefix("data: "))
            for line in resp.iter_lines()
            if line.startswith("data: ")
        ]

    tokens = [e["token"] for e in events if "token" in e]
    assert "".join(tokens) == "Because acquire_lock is not called inside charge_card."
    assert events[-1]["done"] is True
    assert "payments/processor.py::charge_card" in events[-1]["citations"]


def test_chat_missing_incident_returns_404(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    resp = client.post(
        "/incidents/UNKNOWN/chat",
        json={"question": "What happened?"},
    )
    assert resp.status_code == 404
