"""Live smoke check verifying Gemini, Groq, and LLMRouter individually.

Usage:
    .venv/bin/python scripts/smoke_llm.py
"""

import os

from dotenv import load_dotenv

from triage.llm.models import LLMRequest, ProviderError, TaskTier
from triage.llm.providers import GeminiProvider, OpenAICompatibleProvider
from triage.llm.router import LLMRouter


def main() -> None:
    load_dotenv()
    req = LLMRequest(prompt="Reply with one word: READY", max_tokens=16)

    gemini = GeminiProvider()
    try:
        g_resp = gemini.generate(req)
        print(f"[OK]   Gemini ({g_resp.model_name}): {g_resp.content!r} tokens={g_resp.usage.total_tokens}")
    except ProviderError as exc:
        print(f"[FAIL] Gemini: {exc}")

    fast = gemini
    if os.getenv("GROQ_API_KEY"):
        groq = OpenAICompatibleProvider()
        try:
            q_resp = groq.generate(req)
            print(f"[OK]   Groq   ({q_resp.model_name}): {q_resp.content!r} tokens={q_resp.usage.total_tokens}")
            fast = groq
        except ProviderError as exc:
            print(f"[FAIL] Groq:   {exc}")
    else:
        print("[SKIP] GROQ_API_KEY not set.")

    router = LLMRouter(fast_provider=fast, reasoning_provider=gemini)
    resp = router.generate(req, tier=TaskTier.FAST)
    print(f"Router FAST -> {resp.content!r} via {resp.provider_name} (fallback={resp.fallback_used})")
    print(f"Metrics: {router.get_metrics().model_dump()}")


if __name__ == "__main__":
    main()
