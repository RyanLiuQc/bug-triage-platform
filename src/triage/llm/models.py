"""Typed DTOs and domain exceptions for the LLM backbone."""

from enum import Enum

from pydantic import BaseModel, Field


class TaskTier(str, Enum):
    """Workload tier used by LLMRouter to pick the primary provider."""

    FAST = "fast"  # High-TPS extraction, query rewriting, chunk pruning (e.g. Groq)
    REASONING = "reasoning"  # Deep multi-file root-cause synthesis (e.g. Gemini)


class TokenUsage(BaseModel):
    """Normalized token counts returned by any LLM vendor."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMRequest(BaseModel):
    """Vendor-agnostic generation request."""

    prompt: str = Field(min_length=1)
    system_prompt: str | None = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, gt=0)
    response_json: bool = False


class LLMResponse(BaseModel):
    """Normalized generation response with telemetry metadata."""

    content: str
    provider_name: str
    model_name: str
    usage: TokenUsage = Field(default_factory=TokenUsage)
    fallback_used: bool = False


class RouterMetrics(BaseModel):
    """Cumulative token and failover telemetry tracked by LLMRouter."""

    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    calls_by_provider: dict[str, int] = Field(default_factory=dict)
    fallback_count: int = 0


class ProviderError(Exception):
    """Raised when an upstream LLM provider fails (5xx, network timeout, malformed SDK reply)."""

    def __init__(self, provider_name: str, message: str) -> None:
        self.provider_name = provider_name
        super().__init__(f"[{provider_name}] {message}")


class RateLimitError(ProviderError):
    """Raised when an upstream LLM provider returns HTTP 429 / quota exhaustion."""


class AllProvidersFailedError(Exception):
    """Raised by LLMRouter when both primary and fallback providers fail."""
