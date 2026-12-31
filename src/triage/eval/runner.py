"""Objective ground-truth benchmark runner (Hit@1, Hit@3, tokens, latency)."""

from collections.abc import Callable
import json
from pathlib import Path
import time

from pydantic import BaseModel, Field

from triage.graph.models import BugReport
from triage.graph.triage_graph import TriagePipeline
from triage.llm.router import LLMRouter
from triage.rag.pruner import ContextPruner
from triage.rag.retriever import HybridRetriever


class EvalCase(BaseModel):
    """A single ground-truth bug localization test case."""

    incident_id: str
    title: str
    description: str
    stack_trace: str = ""
    expected_file: str
    expected_symbol: str

    def to_bug_report(self) -> BugReport:
        return BugReport(
            incident_id=self.incident_id,
            title=self.title,
            description=self.description,
            stack_trace=self.stack_trace,
        )


class StrategyReport(BaseModel):
    """Aggregated quality, cost, and latency metrics for one prompt strategy."""

    strategy: str
    total_cases: int = Field(ge=0)
    llm_ok_count: int = Field(default=0, ge=0)
    hit_at_1: float = Field(ge=0.0, le=1.0)
    hit_at_3: float = Field(ge=0.0, le=1.0)
    avg_tokens_per_bug: float = Field(ge=0.0)
    avg_latency_ms: float = Field(ge=0.0)
    fallback_count: int = Field(default=0, ge=0)


def load_eval_cases(dataset_path: Path) -> list[EvalCase]:
    """Load ground-truth EvalCases from a JSON file."""
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    return [EvalCase.model_validate(item) for item in raw]


def run_benchmark(
    cases: list[EvalCase],
    retriever: HybridRetriever,
    router_factory: Callable[[], LLMRouter],
    strategies: tuple[str, ...] = ("zero_shot", "cot", "few_shot"),
    *,
    top_k: int = 5,
    token_budget: int = 1000,
    delay_seconds: float = 0.0,
) -> list[StrategyReport]:
    """Evaluate each strategy on identical cases using a fresh LLMRouter per strategy."""
    reports: list[StrategyReport] = []
    for strategy in strategies:
        router = router_factory()
        pruner = ContextPruner(router=router)
        pipeline = TriagePipeline(router=router, retriever=retriever, pruner=pruner)

        hits_1 = 0
        hits_3 = 0
        llm_ok = 0
        elapsed_ms = 0.0

        for idx, case in enumerate(cases):
            t0 = time.perf_counter()
            brief = pipeline.run(
                case.to_bug_report(),
                top_k=top_k,
                token_budget=token_budget,
                strategy=strategy,
            )
            elapsed_ms += (time.perf_counter() - t0) * 1000.0
            if not brief.root_cause.startswith("Synthesis failed") and brief.confidence > 0.0:
                llm_ok += 1

            top_files = brief.suspect_files[:3]
            if top_files and top_files[0] == case.expected_file:
                hits_1 += 1
            if case.expected_file in top_files:
                hits_3 += 1

            if delay_seconds > 0.0 and idx < len(cases) - 1:
                time.sleep(delay_seconds)

        metrics = router.get_metrics()
        total_tokens = metrics.total_prompt_tokens + metrics.total_completion_tokens
        n = max(1, len(cases))

        reports.append(
            StrategyReport(
                strategy=strategy,
                total_cases=len(cases),
                llm_ok_count=llm_ok,
                hit_at_1=hits_1 / n,
                hit_at_3=hits_3 / n,
                avg_tokens_per_bug=total_tokens / n,
                avg_latency_ms=elapsed_ms / n,
                fallback_count=metrics.fallback_count,
            )
        )
    return reports


def format_markdown_table(reports: list[StrategyReport]) -> str:
    """Format StrategyReports into a resume/README-ready Markdown comparison table."""
    lines = [
        "| Strategy | Cases | LLM OK | Hit@1 | Hit@3 | Avg Tokens/Bug | Avg Latency (ms) | Fallbacks |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in reports:
        lines.append(
            f"| `{r.strategy}` | {r.total_cases} | {r.llm_ok_count}/{r.total_cases} | {r.hit_at_1:.1%} | {r.hit_at_3:.1%} "
            f"| {r.avg_tokens_per_bug:.1f} | {r.avg_latency_ms:.1f} | {r.fallback_count} |"
        )
    return "\n".join(lines)
