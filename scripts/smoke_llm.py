"""Optional live smoke check once Milestone 1 unit tests pass.

Usage:
    cp .env.example .env   # add GEMINI_API_KEY (and optionally GROQ_API_KEY)
    .venv/bin/python scripts/smoke_llm.py
"""

import os
from dotenv import load_dotenv

from triage.llm.models import LLMRequest, TaskTier
from triage.llm.providers import GeminiProvider, OpenAICompatibleProvider
from triage.llm.router import LLMRouter


def main() -> None:
    load_dotenv()
    gemini = GeminiProvider()
    fast = (
        OpenAICompatibleProvider()
        if os.getenv("GROQ_API_KEY")
        else gemini
    )
    router = LLMRouter(fast_provider=fast, reasoning_provider=gemini)  # type: ignore[call-arg]

    resp = router.generate(  # type: ignore[attr-defined]
        LLMRequest(prompt="Reply with one word: READY", max_tokens=16),
        tier=TaskTier.FAST,
    )
    print(f"Response: {resp.content!r} via {resp.provider_name} ({resp.model_name})")
    print(f"Metrics:  {router.get_metrics().model_dump()}")  # type: ignore[attr-defined]


if __name__ == "__main__":
    main()
