"""Tier-aware multi-provider LLM router with automatic failover and token accounting.
Wraps LLMProvider
"""
from collections.abc import Iterator
from triage.llm.base import LLMProvider
from triage.llm.models import *


class LLMRouter:
    """TODO: Route FAST vs REASONING tiers, handle ProviderError failover, and track RouterMetrics."""

    def __init__(self, fast_provider: LLMProvider, reasoning_provider: LLMProvider) -> None:
        self.fast_provider = fast_provider
        self.reasoning_provider = reasoning_provider
        self.router_metrics = RouterMetrics()

    def generate(self, request: LLMRequest, tier: TaskTier = TaskTier.REASONING) -> LLMResponse:
        if tier == TaskTier.REASONING:
            try:
                response = self.reasoning_provider.generate(request)
                provider_name = self.reasoning_provider.provider_name
            except(ProviderError):
                try:
                    response = self.fast_provider.generate(request)
                    response.fallback_used = True
                    provider_name = self.fast_provider.provider_name
                    self.router_metrics.fallback_count += 1
                except:
                    raise AllProvidersFailedError("All provider failed")
        else:
            try:
                response = self.fast_provider.generate(request)
                provider_name = self.fast_provider.provider_name
            except(ProviderError):
                try:
                    response = self.reasoning_provider.generate(request)
                    response.fallback_used = True
                    provider_name = self.reasoning_provider.provider_name
                    self.router_metrics.fallback_count += 1
                except:
                    raise AllProvidersFailedError("All provider failed")

        self.router_metrics.total_prompt_tokens += response.usage.prompt_tokens
        self.router_metrics.total_completion_tokens += response.usage.completion_tokens

        self.router_metrics.calls_by_provider[provider_name] =  1 + self.router_metrics.calls_by_provider.get(provider_name, 0)
        return response

    # @staticmethod
    # def _helper_stream(request: LLMRequest, provider: LLMProvider):
    #     stream_resp = provider.stream(request)
    #     for chunk in stream_resp:
    #         yield chunk # provider already handles parsing the LLM chunks
        
            
    def stream(self, request: LLMRequest, tier: TaskTier = TaskTier.REASONING) -> Iterator[str]:
        if tier == TaskTier.REASONING:
            try:
                stream_resp = self.reasoning_provider.stream(request)
                for chunk in stream_resp:
                    yield chunk # provider already handles parsing the LLM chunks
                provider_name = self.reasoning_provider.provider_name
            except(ProviderError):
                # fallback to fast provider
                try:
                    stream_resp = self.fast_provider.stream(request)
                    for chunk in stream_resp:
                        yield chunk
                    provider_name = self.fast_provider.provider_name
                    self.router_metrics.fallback_count += 1
                except:
                    # both fails
                    raise AllProvidersFailedError("All provider failed")
        else:
            try:
                stream_resp = self.fast_provider.stream(request)
                for chunk in stream_resp:
                    yield chunk
                provider_name = self.fast_provider.provider_name
            except(ProviderError):
                # fallback to reasoning provider
                try:
                    stream_resp = self.reasoning_provider.stream(request)
                    for chunk in stream_resp:
                        yield chunk
                    provider_name = self.reasoning_provider.provider_name
                    self.router_metrics.fallback_count += 1
                except:
                    # both fails
                    raise AllProvidersFailedError("All provider failed")

        self.router_metrics.calls_by_provider[provider_name] =  1 + self.router_metrics.calls_by_provider.get(provider_name, 0)
       

    def get_metrics(self) -> RouterMetrics:
        return self.router_metrics
        