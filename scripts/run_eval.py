"""CLI to benchmark zero_shot vs. cot vs. few_shot across the 15-bug ground-truth dataset.

Usage:
    .venv/bin/python scripts/run_eval.py --mock          # Offline deterministic dry-run
    .venv/bin/python scripts/run_eval.py                 # Live Gemini + Groq benchmark
"""

import argparse
from collections.abc import Iterator
import json
import os
from pathlib import Path
import re

from dotenv import load_dotenv

from triage.eval.runner import format_markdown_table, load_eval_cases, run_benchmark
from triage.llm.base import LLMProvider
from triage.llm.models import LLMRequest, LLMResponse, TokenUsage
from triage.llm.providers import GeminiProvider, OpenAICompatibleProvider
from triage.llm.router import LLMRouter
from triage.rag.chunker import chunk_repository
from triage.rag.index import CodeIndex, HashEmbedder
from triage.rag.retriever import HybridRetriever


class _OfflineMockProvider(LLMProvider):
    """Heuristic offline mock so `--mock` demonstrates end-to-end eval reporting at $0."""

    def __init__(self, name: str) -> None:
        self._name = name

    @property
    def provider_name(self) -> str:
        return self._name

    def generate(self, request: LLMRequest) -> LLMResponse:
        prompt_tokens = max(10, len(request.prompt) // 4)
        if request.response_json and "relevant_ids" in (request.system_prompt or ""):
            ids = re.findall(r"ID:\s*([^\s|]+)", request.prompt)[:3]
            content = json.dumps({"relevant_ids": ids})
        elif request.response_json:
            target_text = request.prompt.split("Now analyze the target bug below:", maxsplit=1)[-1]
            files = list(dict.fromkeys(re.findall(r"#\s*([^\s:]+)::", target_text)))[:3]
            content = json.dumps(
                {
                    "suspect_files": files,
                    "root_cause": "Simulated offline root cause.",
                    "suggested_fix": "Simulated offline fix.",
                    "confidence": 0.85,
                }
            )
        else:
            content = request.prompt[:120]
        return LLMResponse(
            content=content,
            provider_name=self._name,
            model_name=f"{self._name}-offline",
            usage=TokenUsage(prompt_tokens=prompt_tokens, completion_tokens=max(10, len(content) // 4)),
        )

    def stream(self, request: LLMRequest) -> Iterator[str]:
        yield self.generate(request).content


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark prompt strategies on 15 ground-truth bugs.")
    parser.add_argument("--repo", type=Path, default=Path("benchmarks/sample_repo"))
    parser.add_argument("--dataset", type=Path, default=Path("benchmarks/bugs_15.json"))
    parser.add_argument("--mock", action="store_true", help="Run offline with deterministic mock providers.")
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Seconds to pause between bugs to stay under free-tier RPM limits (e.g. 2.0).",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["zero_shot", "cot", "few_shot"],
        help="Prompt strategies to evaluate (subset of: zero_shot cot few_shot).",
    )
    args = parser.parse_args()

    load_dotenv()
    chunks = chunk_repository(args.repo)
    retriever = HybridRetriever(index=CodeIndex(chunks, embedder=HashEmbedder()))
    cases = load_eval_cases(args.dataset)

    def make_router() -> LLMRouter:
        if args.mock:
            return LLMRouter(
                fast_provider=_OfflineMockProvider("groq-mock"),
                reasoning_provider=_OfflineMockProvider("gemini-mock"),
            )
        gemini = GeminiProvider()
        fast = OpenAICompatibleProvider() if os.getenv("GROQ_API_KEY") else gemini
        return LLMRouter(fast_provider=fast, reasoning_provider=gemini)

    reports = run_benchmark(
        cases=cases,
        retriever=retriever,
        router_factory=make_router,
        strategies=tuple(args.strategies),
        delay_seconds=args.delay,
    )
    print(format_markdown_table(reports))


if __name__ == "__main__":
    main()
