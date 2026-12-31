"""Contract and integration tests for Milestone 5: Prompt Strategies and 15-Bug Eval Harness."""

from collections.abc import Iterator
import json
from pathlib import Path
import re

import pytest

from triage.eval.prompts import VALID_STRATEGIES, build_synthesis_prompt
from triage.eval.runner import format_markdown_table, load_eval_cases, run_benchmark
from triage.graph.models import BugReport
from triage.graph.triage_graph import TriagePipeline
from triage.llm.base import LLMProvider
from triage.llm.models import LLMRequest, LLMResponse, TokenUsage
from triage.llm.router import LLMRouter
from triage.rag.chunker import chunk_repository
from triage.rag.index import CodeIndex, HashEmbedder
from triage.rag.pruner import ContextPruner
from triage.rag.retriever import HybridRetriever

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_REPO = REPO_ROOT / "benchmarks" / "sample_repo"
BUGS_DATASET = REPO_ROOT / "benchmarks" / "bugs_15.json"


class RecordingEvalProvider(LLMProvider):
    """Fake provider that records prompts and extracts file paths from code_context."""

    def __init__(self, name: str) -> None:
        self._name = name
        self.requests: list[LLMRequest] = []

    @property
    def provider_name(self) -> str:
        return self._name

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if request.response_json and "relevant_ids" in (request.system_prompt or ""):
            ids = re.findall(r"ID:\s*([^\s|]+)", request.prompt)[:2]
            content = json.dumps({"relevant_ids": ids})
        elif request.response_json:
            files = list(dict.fromkeys(re.findall(r"#\s*([^\s:]+)::", request.prompt)))[:3]
            content = json.dumps(
                {
                    "suspect_files": files,
                    "root_cause": "Localized via retrieved code.",
                    "suggested_fix": "Patch the identified bug.",
                    "confidence": 0.9,
                }
            )
        else:
            content = request.prompt
        return LLMResponse(
            content=content,
            provider_name=self._name,
            model_name=f"{self._name}-eval",
            usage=TokenUsage(
                prompt_tokens=max(10, len(request.prompt) // 4),
                completion_tokens=max(10, len(content) // 4),
            ),
        )

    def stream(self, request: LLMRequest) -> Iterator[str]:
        yield self.generate(request).content


def test_benchmark_dataset_matches_sample_repo_chunks() -> None:
    chunks = chunk_repository(SAMPLE_REPO)
    chunk_ids = {c.chunk_id for c in chunks}
    cases = load_eval_cases(BUGS_DATASET)

    assert len(cases) == 15
    for case in cases:
        expected_id = f"{case.expected_file}::{case.expected_symbol}"
        assert expected_id in chunk_ids, f"Missing benchmark target: {expected_id}"


def test_build_synthesis_prompt_strategies_are_distinct_and_validated() -> None:
    bug = BugReport(
        incident_id="BUG-01",
        title="Double charge",
        description="charge_card billed twice",
    )
    code_ctx = "# payments/processor.py::charge_card (lines 6-11)\ndef charge_card(): pass"

    outputs = {s: build_synthesis_prompt(bug, code_ctx, strategy=s) for s in VALID_STRATEGIES}
    # All three strategies must produce distinct (system_prompt, user_prompt) pairs
    assert len(set(outputs.values())) == 3
    # few_shot should include worked example(s), making it longer than zero_shot
    zero_len = len(outputs["zero_shot"][0]) + len(outputs["zero_shot"][1])
    few_len = len(outputs["few_shot"][0]) + len(outputs["few_shot"][1])
    assert few_len > zero_len

    with pytest.raises(ValueError):
        build_synthesis_prompt(bug, code_ctx, strategy="invalid_strategy")


def test_triage_pipeline_uses_selected_prompt_strategy() -> None:
    chunks = chunk_repository(SAMPLE_REPO)
    retriever = HybridRetriever(index=CodeIndex(chunks, embedder=HashEmbedder()))
    bug = load_eval_cases(BUGS_DATASET)[0].to_bug_report()

    fast_zero, deep_zero = RecordingEvalProvider("groq"), RecordingEvalProvider("gemini")
    router_zero = LLMRouter(fast_provider=fast_zero, reasoning_provider=deep_zero)
    TriagePipeline(router_zero, retriever, ContextPruner(router_zero)).run(bug, strategy="zero_shot")

    fast_few, deep_few = RecordingEvalProvider("groq"), RecordingEvalProvider("gemini")
    router_few = LLMRouter(fast_provider=fast_few, reasoning_provider=deep_few)
    TriagePipeline(router_few, retriever, ContextPruner(router_few)).run(bug, strategy="few_shot")

    assert len(deep_zero.requests) == 1
    assert len(deep_few.requests) == 1
    assert (deep_zero.requests[0].system_prompt, deep_zero.requests[0].prompt) != (
        deep_few.requests[0].system_prompt,
        deep_few.requests[0].prompt,
    )


def test_eval_runner_scores_15_bugs_and_formats_markdown_table() -> None:
    chunks = chunk_repository(SAMPLE_REPO)
    retriever = HybridRetriever(index=CodeIndex(chunks, embedder=HashEmbedder()))
    cases = load_eval_cases(BUGS_DATASET)

    reports = run_benchmark(
        cases=cases,
        retriever=retriever,
        router_factory=lambda: LLMRouter(
            fast_provider=RecordingEvalProvider("groq"),
            reasoning_provider=RecordingEvalProvider("gemini"),
        ),
        strategies=VALID_STRATEGIES,
    )
    assert len(reports) == 3
    for report in reports:
        assert report.total_cases == 15
        assert report.hit_at_3 >= report.hit_at_1
        assert report.avg_tokens_per_bug > 0

    table = format_markdown_table(reports)
    assert "| `zero_shot` |" in table
    assert "| `cot` |" in table
    assert "| `few_shot` |" in table
