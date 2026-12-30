"""Typed DTOs and LangGraph shared state definition for batch incident triage."""

from typing import TypedDict

from pydantic import BaseModel, Field

from triage.rag.models import PruneResult, ScoredChunk


class BugReport(BaseModel):
    """Raw incident or bug ticket submitted for automated triage."""

    incident_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    stack_trace: str = ""

    def as_text(self) -> str:
        """Render the bug report as a compact text block for retrieval & prompts."""
        parts = [f"Title: {self.title}", f"Description: {self.description}"]
        if self.stack_trace.strip():
            parts.append(f"Stack Trace:\n{self.stack_trace.strip()}")
        return "\n".join(parts)


class RootCauseBrief(BaseModel):
    """Structured triage output emitted by the LangGraph pipeline."""

    incident_id: str = Field(min_length=1)
    suspect_files: list[str] = Field(default_factory=list)
    root_cause: str
    suggested_fix: str
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_chunk_ids: list[str] = Field(default_factory=list)


class TriageState(TypedDict, total=False):
    """Shared state baton passed between LangGraph nodes.

    Each node reads the fields it needs and returns a dict with ONLY the
    new fields it produced; LangGraph merges those updates into the state.
    """

    bug: BugReport
    top_k: int
    token_budget: int
    strategy: str
    search_query: str
    retrieved_chunks: list[ScoredChunk]
    prune_result: PruneResult
    brief: RootCauseBrief
