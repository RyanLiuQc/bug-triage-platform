"""Synthesis prompt strategies (zero_shot, cot, few_shot) for cost-vs-accuracy benchmarking.

`build_synthesis_prompt(bug, code_context, strategy="cot") -> tuple[str, str]`
returning `(system_prompt, user_prompt)` for:
  - "zero_shot": Minimal direct JSON extraction (lowest token cost baseline).
  - "cot":       Chain-of-thought step-by-step reasoning before final JSON verdict.
  - "few_shot":  Includes 1-2 worked bug-triage JSON examples for format & file-citation precision.
Raise `ValueError` for any unknown strategy name.
"""

from typing import Literal

from triage.graph.models import BugReport

PromptStrategy = Literal["zero_shot", "cot", "few_shot"]
VALID_STRATEGIES: tuple[PromptStrategy, ...] = ("zero_shot", "cot", "few_shot")


def build_synthesis_prompt(
    bug: BugReport,
    code_context: str,
    strategy: str = "cot",
) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) tailored to `strategy`."""
    raise NotImplementedError("Implement prompt strategies.")
