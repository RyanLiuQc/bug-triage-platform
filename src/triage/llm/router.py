"""Tier-aware multi-provider LLM router with automatic failover and token accounting.
Wraps LLMProvider
"""
from collections.abc import Iterator
from triage.llm.base import LLMProvider
from triage.llm.models import RouterMetrics, TaskTier, LLMRequest, LLMResponse, ProviderError, AllProvidersFailedError


class LLMRouter:
    """Route FAST vs REASONING tiers, handle ProviderError failover, and track RouterMetrics."""

    def __init__(self, fast_provider: LLMProvider, reasoning_provider: LLMProvider) -> None:
        self.fast_provider = fast_provider
        self.reasoning_provider = reasoning_provider
        self.router_metrics = RouterMetrics()

    def generate(self, request: LLMRequest, tier: TaskTier = TaskTier.REASONING) -> LLMResponse:
        last_error: ProviderError | None = None
        for idx, provider in enumerate(self._provider_chain(tier)):
            try:
                response = provider.generate(request)
                if idx > 0:
                    response.fallback_used = True
                    self.router_metrics.fallback_count += 1

                # metrics update
                provider_name = provider.provider_name
                self.router_metrics.total_prompt_tokens += response.usage.prompt_tokens
                self.router_metrics.total_completion_tokens += response.usage.completion_tokens
                self.router_metrics.calls_by_provider[provider_name] =  1 + self.router_metrics.calls_by_provider.get(provider_name, 0)
                return response
                
            except ProviderError as exc:
                last_error = exc
        raise AllProvidersFailedError("All provider failed") from last_error
            
    def stream(self, request: LLMRequest, tier: TaskTier = TaskTier.REASONING) -> Iterator[str]:
        last_error: ProviderError | None = None
        for idx, provider in enumerate(self._provider_chain(tier)):
            yield_any = False
            try:
                stream_resp = provider.stream(request)
                for chunk in stream_resp:
                    yield_any = True
                    yield chunk # provider already handles parsing the LLM chunks

                if idx > 0:
                    self.router_metrics.fallback_count += 1

                provider_name = provider.provider_name
                self.router_metrics.calls_by_provider[provider_name] =  1 + self.router_metrics.calls_by_provider.get(provider_name, 0)
                return # stop loop if success
            except ProviderError as exc:
                # fallback to fast provider in next iteration
                if yield_any:
                    raise # partial mesasge alr sent, do not try a second answer
                last_error = exc

        # both fails
        raise AllProvidersFailedError("All provider failed") from last_error

    def _provider_chain(self, tier: TaskTier) -> tuple[LLMProvider, LLMProvider]:
        if tier == TaskTier.FAST:
            return (self.fast_provider, self.reasoning_provider)
        return (self.reasoning_provider, self.fast_provider)

    def get_metrics(self) -> RouterMetrics:
        return self.router_metrics.model_copy(deep=True) # a copy of the router_metrics

    