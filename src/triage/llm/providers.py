"""Concrete SDK adapters for Google Gemini and OpenAI-compatible (Groq) endpoints."""

from collections.abc import Iterator
import os

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from openai import APIStatusError, APITimeoutError, OpenAI, omit
from openai import RateLimitError as OpenAIRateLimitError
from openai.types.chat import ChatCompletionMessageParam
from openai.types.shared_params.response_format_json_object import ResponseFormatJSONObject

from triage.llm.base import LLMProvider
from triage.llm.models import LLMRequest, LLMResponse, ProviderError, RateLimitError, TokenUsage


class GeminiProvider(LLMProvider):
    """Adapter around the official `google-genai` SDK."""

    def __init__(
        self,
        model_name: str = "gemini-3.5-flash-lite",
        api_key: str | None = None,
    ) -> None:
        resolved_key = api_key or os.getenv("GEMINI_API_KEY")
        if not resolved_key:
            raise ValueError("GEMINI_API_KEY must be passed or set in environment.")
        self._model_name = model_name
        self._client = genai.Client(api_key=resolved_key)

    @property
    def provider_name(self) -> str:
        return "gemini"

    def _build_config(self, request: LLMRequest) -> genai_types.GenerateContentConfig:
        return genai_types.GenerateContentConfig(
            system_instruction=request.system_prompt,
            temperature=request.temperature,
            max_output_tokens=request.max_tokens,
            response_mime_type="application/json" if request.response_json else None,
        )

    def generate(self, request: LLMRequest) -> LLMResponse:
        try:
            resp = self._client.models.generate_content(
                model=self._model_name,
                contents=request.prompt,
                config=self._build_config(request),
            )
        except genai_errors.APIError as exc:
            if exc.code == 429:
                raise RateLimitError(self.provider_name, str(exc)) from exc
            raise ProviderError(self.provider_name, str(exc)) from exc
        except Exception as exc:
            raise ProviderError(self.provider_name, str(exc)) from exc

        meta = resp.usage_metadata
        usage = TokenUsage(
            prompt_tokens=(meta.prompt_token_count or 0) if meta else 0,
            completion_tokens=(meta.candidates_token_count or 0) if meta else 0,
        )
        return LLMResponse(
            content=resp.text or "",
            provider_name=self.provider_name,
            model_name=self._model_name,
            usage=usage,
        )

    def stream(self, request: LLMRequest) -> Iterator[str]:
        try:
            stream_resp = self._client.models.generate_content_stream(
                model=self._model_name,
                contents=request.prompt,
                config=self._build_config(request),
            )
            for chunk in stream_resp:
                if chunk.text:
                    yield chunk.text
        except genai_errors.APIError as exc:
            if exc.code == 429:
                raise RateLimitError(self.provider_name, str(exc)) from exc
            raise ProviderError(self.provider_name, str(exc)) from exc
        except Exception as exc:
            raise ProviderError(self.provider_name, str(exc)) from exc


class OpenAICompatibleProvider(LLMProvider):
    """Adapter around the `openai` SDK (defaults to Groq's OpenAI-compatible API)."""

    def __init__(
        self,
        model_name: str = "openai/gpt-oss-20b",
        api_key: str | None = None,
        base_url: str = "https://api.groq.com/openai/v1",
        name: str = "groq",
    ) -> None:
        resolved_key = api_key or os.getenv("GROQ_API_KEY")
        if not resolved_key:
            raise ValueError("API key must be passed or GROQ_API_KEY set in environment.")
        self._model_name = model_name
        self._provider_name = name
        self._client = OpenAI(api_key=resolved_key, base_url=base_url)

    @property
    def provider_name(self) -> str:
        return self._provider_name

    def _build_messages(self, request: LLMRequest) -> list[ChatCompletionMessageParam]:
        messages: list[ChatCompletionMessageParam] = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.prompt})
        return messages

    def generate(self, request: LLMRequest) -> LLMResponse:
        is_reasoning_model = "gpt-oss" in self._model_name
        effective_max_tokens = max(request.max_tokens, 512) if is_reasoning_model else request.max_tokens
        try:
            resp = self._client.chat.completions.create(
                model=self._model_name,
                messages=self._build_messages(request),
                temperature=request.temperature,
                max_tokens=effective_max_tokens,
                reasoning_effort="low" if is_reasoning_model else omit,
                response_format=ResponseFormatJSONObject(type="json_object") if request.response_json else omit,
            )
        except OpenAIRateLimitError as exc:
            raise RateLimitError(self.provider_name, str(exc)) from exc
        except (APIStatusError, APITimeoutError) as exc:
            raise ProviderError(self.provider_name, str(exc)) from exc
        except Exception as exc:
            raise ProviderError(self.provider_name, str(exc)) from exc

        content = resp.choices[0].message.content or ""
        usage = TokenUsage(
            prompt_tokens=resp.usage.prompt_tokens if resp.usage else 0,
            completion_tokens=resp.usage.completion_tokens if resp.usage else 0,
        )
        return LLMResponse(
            content=content,
            provider_name=self.provider_name,
            model_name=self._model_name,
            usage=usage,
        )

    def stream(self, request: LLMRequest) -> Iterator[str]:
        try:
            stream_resp = self._client.chat.completions.create(
                model=self._model_name,
                messages=self._build_messages(request),
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                stream=True,
            )
            for chunk in stream_resp:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except OpenAIRateLimitError as exc:
            raise RateLimitError(self.provider_name, str(exc)) from exc
        except (APIStatusError, APITimeoutError) as exc:
            raise ProviderError(self.provider_name, str(exc)) from exc
        except Exception as exc:
            raise ProviderError(self.provider_name, str(exc)) from exc
