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

    if strategy not in VALID_STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy!r}")

    base_user = f"Bug Report:\n{bug.as_text()}\n\nRelevant Code:\n{code_context}"

    if strategy == "zero_shot":
        system_prompt = (
            "Analyze the bug using the provided code. Respond strictly in JSON: "
            '{"suspect_files": ["path/to/file.py"], "root_cause": "...", '
            '"suggested_fix": "...", "confidence": 0.0}'
        )
        return system_prompt, base_user

    # chain of thought
    if strategy == "cot":
        system_prompt = (
            "You are a senior debugging engineer. Trace the bug step-by-step: "
            "1) map symptoms/stack trace to candidate functions, "
            "2) identify the exact broken line or missing guard, "
            "3) propose a concrete fix. "
            "Respond strictly in JSON: "
            '{"reasoning": "...", "suspect_files": ["path/to/file.py"], '
            '"root_cause": "...", "suggested_fix": "...", "confidence": 0.0}'
        )
        return system_prompt, base_user

    # strategy == "few_shot"
    system_prompt = (
        "You are a senior debugging engineer. Follow the example format and cite "
        "exact relative file paths from the provided code. Respond strictly in JSON."
    )
    examples = (
        "Example 1:\n"
        "Bug Report:\n"
        "Title: Division by zero on empty cart\n"
        "Description: compute_avg crashes when items list is empty.\n\n"
        "Relevant Code:\n"
        "# billing/stats.py::compute_avg (lines 1-3)\n"
        "def compute_avg(prices: list[int]) -> float:\n"
        "    return sum(prices) / len(prices)\n\n"
        "JSON Output:\n"
        '{"suspect_files": ["billing/stats.py"], '
        '"root_cause": "compute_avg divides by len(prices) without checking if prices is empty.", '
        '"suggested_fix": "Return 0.0 early when not prices.", '
        '"confidence": 0.95}\n\n'
        "---\nNow analyze the target bug below:\n\n"
    )
    return system_prompt, f"{examples}{base_user}"