"""Contract and unit tests for Milestone 2: AST Chunker, HybridRetriever, and ContextPruner."""

from collections.abc import Iterator
import json
from pathlib import Path

from numpy.typing import NDArray
import numpy as np

from triage.llm.base import LLMProvider
from triage.llm.models import LLMRequest, LLMResponse, RateLimitError, TokenUsage
from triage.llm.router import LLMRouter
from triage.rag.chunker import chunk_repository
from triage.rag.index import CodeIndex, Embedder
from triage.rag.models import CodeChunk, ScoredChunk
from triage.rag.pruner import ContextPruner
from triage.rag.retriever import HybridRetriever


class StubEmbedder(Embedder):
    """Controlled 2D embedder so tests can separate semantic hits from keyword hits."""

    def embed_texts(self, texts: list[str]) -> NDArray[np.float32]:
        vecs: list[list[float]] = []
        for t in texts:
            low = t.lower()
            if "double" in low or "idempotency" in low or "charge_card" in low:
                vecs.append([1.0, 0.0])
            else:
                vecs.append([0.0, 1.0])
        arr = np.asarray(vecs, dtype=np.float32)
        return arr


class ScriptedProvider(LLMProvider):
    """Fake LLMProvider returning a scripted string (or raising an error)."""

    def __init__(
        self,
        name: str,
        reply: str = "",
        error: Exception | None = None,
    ) -> None:
        self._name = name
        self._reply = reply
        self._error = error
        self.last_request: LLMRequest | None = None

    @property
    def provider_name(self) -> str:
        return self._name

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.last_request = request
        if self._error is not None:
            raise self._error
        return LLMResponse(
            content=self._reply,
            provider_name=self._name,
            model_name=f"{self._name}-mock",
            usage=TokenUsage(prompt_tokens=25, completion_tokens=10),
        )

    def stream(self, request: LLMRequest) -> Iterator[str]:
        yield self._reply


def _sample_chunks() -> list[CodeChunk]:
    return [
        CodeChunk(
            chunk_id="payments/processor.py::charge_card",
            file_path="payments/processor.py",
            symbol_name="charge_card",
            start_line=10,
            end_line=35,
            source="def charge_card(order_id: str, amount: int) -> str:\n    # missing idempotency key check\n    return stripe_charge(amount)\n",
        ),
        CodeChunk(
            chunk_id="orders/locks.py::acquire_order_mutex",
            file_path="orders/locks.py",
            symbol_name="acquire_order_mutex",
            start_line=1,
            end_line=20,
            source="def acquire_order_mutex(order_id: str) -> None:\n    raise OrderLockTimeoutError('lock timeout')\n",
        ),
        CodeChunk(
            chunk_id="utils/logger.py::format_log",
            file_path="utils/logger.py",
            symbol_name="format_log",
            start_line=1,
            end_line=12,
            source="def format_log(msg: str) -> str:\n    return f'[INFO] {msg}'\n",
        ),
    ]


def test_ast_chunker_extracts_functions_and_methods(tmp_path: Path) -> None:
    src_file = tmp_path / "service.py"
    src_file.write_text(
        "def helper(x: int) -> int:\n"
        "    return x + 1\n\n"
        "class CartService:\n"
        "    def checkout(self) -> bool:\n"
        "        return True\n",
        encoding="utf-8",
    )
    chunks = chunk_repository(tmp_path)
    ids = [c.chunk_id for c in chunks]
    assert "service.py::helper" in ids
    assert "service.py::CartService.checkout" in ids


def test_hybrid_retriever_fuses_bm25_and_vector_via_rrf() -> None:
    chunks = _sample_chunks()
    index = CodeIndex(chunks, embedder=StubEmbedder())
    retriever = HybridRetriever(index=index, rrf_k=60)

    # Query has exact BM25 token 'OrderLockTimeoutError' AND semantic match 'double'
    results = retriever.retrieve("double charge with OrderLockTimeoutError", top_k=2)

    assert len(results) == 2
    returned_ids = {r.chunk.chunk_id for r in results}
    assert "payments/processor.py::charge_card" in returned_ids
    assert "orders/locks.py::acquire_order_mutex" in returned_ids
    assert results[0].score >= results[1].score > 0.0


def test_hybrid_retriever_populates_1_based_component_ranks() -> None:
    index = CodeIndex(_sample_chunks(), embedder=StubEmbedder())
    retriever = HybridRetriever(index=index, rrf_k=60)

    results = retriever.retrieve("OrderLockTimeoutError", top_k=3)
    top = results[0]
    assert top.chunk.chunk_id == "orders/locks.py::acquire_order_mutex"
    assert top.bm25_rank == 1
    assert top.vector_rank is not None and top.vector_rank >= 1


def test_context_pruner_filters_via_fast_tier_and_respects_budget() -> None:
    chunks = _sample_chunks()
    scored = [
        ScoredChunk(chunk=chunks[2], score=0.030, bm25_rank=1, vector_rank=2),  # noisy logger ranked #1!
        ScoredChunk(chunk=chunks[0], score=0.029, bm25_rank=2, vector_rank=1),  # real payment bug
        ScoredChunk(chunk=chunks[1], score=0.020, bm25_rank=3, vector_rank=3),
    ]
    fast = ScriptedProvider(
        name="groq",
        reply=json.dumps({"relevant_ids": ["payments/processor.py::charge_card"]}),
    )
    reasoning = ScriptedProvider(name="gemini", reply="{}")
    router = LLMRouter(fast_provider=fast, reasoning_provider=reasoning)

    pruner = ContextPruner(router=router)
    result = pruner.prune(
        bug_report="Users charged twice on slow wifi",
        candidates=scored,
        token_budget=500,
    )

    assert result.used_llm_filter is True
    assert [c.chunk.chunk_id for c in result.kept_chunks] == ["payments/processor.py::charge_card"]
    assert result.dropped_count == 2
    assert result.total_tokens == chunks[0].estimated_tokens
    # Verify ContextPruner routed to FAST tier (groq), NOT REASONING tier (gemini)
    assert router.get_metrics().calls_by_provider == {"groq": 1}


def test_context_pruner_enforces_token_budget_greedily() -> None:
    big_chunk = CodeChunk(
        chunk_id="big.py::huge_fn",
        file_path="big.py",
        symbol_name="huge_fn",
        start_line=1,
        end_line=50,
        source="x = 1\n" * 200,  # 1200 chars -> ~300 tokens
    )
    small_chunk = _sample_chunks()[0]  # ~29 tokens
    scored = [
        ScoredChunk(chunk=big_chunk, score=0.05),
        ScoredChunk(chunk=small_chunk, score=0.04),
    ]

    pruner = ContextPruner(router=None)
    result = pruner.prune("double charge", candidates=scored, token_budget=100)

    assert result.used_llm_filter is False
    assert [c.chunk.chunk_id for c in result.kept_chunks] == ["payments/processor.py::charge_card"]
    assert result.total_tokens <= 100
    assert result.dropped_count == 1


def test_context_pruner_degrades_gracefully_on_bad_json_or_provider_outage() -> None:
    chunks = _sample_chunks()
    scored = [
        ScoredChunk(chunk=chunks[0], score=0.04),
        ScoredChunk(chunk=chunks[1], score=0.03),
    ]

    # Case 1: FAST returns garbage non-JSON
    garbage_fast = ScriptedProvider(name="groq", reply="not valid json!!")
    router_bad_json = LLMRouter(
        fast_provider=garbage_fast,
        reasoning_provider=ScriptedProvider(name="gemini", reply="still bad"),
    )
    res1 = ContextPruner(router=router_bad_json).prune("bug", scored, token_budget=500)
    assert res1.used_llm_filter is False
    assert len(res1.kept_chunks) == 2

    # Case 2: Both providers down (AllProvidersFailedError)
    down_fast = ScriptedProvider(name="groq", error=RateLimitError("groq", "429"))
    down_deep = ScriptedProvider(name="gemini", error=RateLimitError("gemini", "429"))
    router_down = LLMRouter(fast_provider=down_fast, reasoning_provider=down_deep)
    res2 = ContextPruner(router=router_down).prune("bug", scored, token_budget=500)
    assert res2.used_llm_filter is False
    assert len(res2.kept_chunks) == 2
