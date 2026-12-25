"""Contract and unit tests for Milestone 1: LLMProvider ABC and LLMRouter."""

from collections.abc import Iterator
import pytest

from triage.llm.base import LLMProvider
from triage.llm.models import (
    AllProvidersFailedError,
    LLMRequest,
    LLMResponse,
    ProviderError,
    RateLimitError,
    TaskTier,
    TokenUsage,
)
from triage.llm.router import LLMRouter


class FakeProvider(LLMProvider):
    """Deterministic fake provider for unit tests (zero live API calls)."""

    def __init__(
        self,
        name: str,
        reply: str = "ok",
        prompt_tokens: int = 10,
        completion_tokens: int = 5,
        error_to_raise: Exception | None = None,
    ) -> None:
        self._name = name
        self._reply = reply
        self._usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
        self._error_to_raise = error_to_raise
        self.call_count = 0

    @property
    def provider_name(self) -> str:
        return self._name

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.call_count += 1
        if self._error_to_raise is not None:
            raise self._error_to_raise
        return LLMResponse(
            content=f"{self._reply}:{request.prompt}",
            provider_name=self._name,
            model_name=f"{self._name}-mock-v1",
            usage=self._usage,
        )

    def stream(self, request: LLMRequest) -> Iterator[str]:
        self.call_count += 1
        if self._error_to_raise is not None:
            raise self._error_to_raise
        yield from self._reply.split(" ")


def test_llm_provider_is_strict_abc() -> None:
    """LLMProvider itself and incomplete subclasses must raise TypeError on instantiation."""
    with pytest.raises(TypeError):
        LLMProvider()  # type: ignore[abstract]

    class IncompleteProvider(LLMProvider):
        @property
        def provider_name(self) -> str:
            return "incomplete"

    with pytest.raises(TypeError):
        IncompleteProvider()  # type: ignore[abstract]


def test_router_dispatches_by_task_tier() -> None:
    fast = FakeProvider(name="groq", reply="fast_out", prompt_tokens=20, completion_tokens=8)
    reasoning = FakeProvider(name="gemini", reply="deep_out", prompt_tokens=100, completion_tokens=40)
    router = LLMRouter(fast_provider=fast, reasoning_provider=reasoning)

    req = LLMRequest(prompt="extract symbols")
    fast_resp = router.generate(req, tier=TaskTier.FAST)
    assert fast_resp.provider_name == "groq"
    assert fast_resp.fallback_used is False

    deep_resp = router.generate(req, tier=TaskTier.REASONING)
    assert deep_resp.provider_name == "gemini"
    assert deep_resp.fallback_used is False


def test_router_falls_back_on_rate_limit_and_tracks_metrics() -> None:
    throttled_fast = FakeProvider(
        name="groq",
        error_to_raise=RateLimitError("groq", "429 RPM exceeded"),
    )
    backup_reasoning = FakeProvider(
        name="gemini",
        reply="rescued",
        prompt_tokens=30,
        completion_tokens=12,
    )
    router = LLMRouter(fast_provider=throttled_fast, reasoning_provider=backup_reasoning)

    resp = router.generate(LLMRequest(prompt="prune chunks"), tier=TaskTier.FAST)

    assert resp.provider_name == "gemini"
    assert resp.fallback_used is True
    assert throttled_fast.call_count == 1
    assert backup_reasoning.call_count == 1

    metrics = router.get_metrics()
    assert metrics.fallback_count == 1
    assert metrics.total_prompt_tokens == 30
    assert metrics.total_completion_tokens == 12
    assert metrics.calls_by_provider == {"gemini": 1}


def test_router_raises_all_providers_failed_when_both_fail() -> None:
    broken_fast = FakeProvider(
        name="groq",
        error_to_raise=RateLimitError("groq", "429 quota"),
    )
    broken_reasoning = FakeProvider(
        name="gemini",
        error_to_raise=ProviderError("gemini", "503 unavailable"),
    )
    router = LLMRouter(fast_provider=broken_fast, reasoning_provider=broken_reasoning)

    with pytest.raises(AllProvidersFailedError):
        router.generate(LLMRequest(prompt="analyze crash"), tier=TaskTier.REASONING)


def test_router_accumulates_tokens_across_multiple_calls() -> None:
    fast = FakeProvider(name="groq", prompt_tokens=15, completion_tokens=5)
    reasoning = FakeProvider(name="gemini", prompt_tokens=80, completion_tokens=25)
    router = LLMRouter(fast_provider=fast, reasoning_provider=reasoning)

    router.generate(LLMRequest(prompt="q1"), tier=TaskTier.FAST)
    router.generate(LLMRequest(prompt="q2"), tier=TaskTier.FAST)
    router.generate(LLMRequest(prompt="q3"), tier=TaskTier.REASONING)

    metrics = router.get_metrics()
    assert metrics.total_prompt_tokens == 15 + 15 + 80
    assert metrics.total_completion_tokens == 5 + 5 + 25
    assert metrics.calls_by_provider == {"groq": 2, "gemini": 1}
    assert metrics.fallback_count == 0


def test_router_stream_yields_chunks_and_falls_back_on_error() -> None:
    broken_reasoning = FakeProvider(
        name="gemini",
        error_to_raise=ProviderError("gemini", "stream init failed"),
    )
    backup_fast = FakeProvider(name="groq", reply="hello streaming world")
    router = LLMRouter(fast_provider=backup_fast, reasoning_provider=broken_reasoning)

    chunks = list(router.stream(LLMRequest(prompt="explain bug"), tier=TaskTier.REASONING))
    assert chunks == ["hello", "streaming", "world"]
    assert router.get_metrics().fallback_count == 1

def test_router_stream_router_stream_fast_tier() -> None:
    fast = FakeProvider(name='groq', reply='fast stream')
    reasoning = FakeProvider(name='gemini', reply='deep stream')
    router = LLMRouter(fast_provider=fast, reasoning_provider=reasoning)

    chunks = list(router.stream(LLMRequest(prompt='hi'), tier=TaskTier.FAST))
    assert chunks == ['fast', 'stream']