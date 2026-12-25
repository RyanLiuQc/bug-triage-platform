"""Abstract interface contract for all LLM providers.
"""
from collections.abc import Iterator

from abc import ABC, abstractmethod
from triage.llm.models import LLMRequest, LLMResponse

class LLMProvider(ABC):
    """TODO: Inherit from ABC and define the abstract interface contract."""
    
    @property
    @abstractmethod
    def provider_name(self) -> str:
        raise NotImplementedError()
    
    @abstractmethod
    def generate(self, request: LLMRequest) -> LLMResponse:
        raise NotImplementedError()

    @abstractmethod
    def stream(self, request: LLMRequest) -> Iterator[str]:
        raise NotImplementedError()