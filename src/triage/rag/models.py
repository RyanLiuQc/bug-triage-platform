"""Typed DTOs for AST code chunks, hybrid search rankings, and context pruning."""

from pydantic import BaseModel, Field


class CodeChunk(BaseModel):
    """A single AST-aligned Python function, method, class, or module block."""

    chunk_id: str = Field(min_length=1)
    file_path: str = Field(min_length=1)
    symbol_name: str = Field(min_length=1)
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    source: str = Field(min_length=1)

    @property
    def estimated_tokens(self) -> int:
        """Fast deterministic token approximation (~4 chars per token for code)."""
        return max(1, len(self.source) // 4)


class ScoredChunk(BaseModel):
    """A CodeChunk paired with its fused hybrid retrieval score and component ranks."""

    chunk: CodeChunk
    score: float
    bm25_rank: int | None = None  # 1-based rank in BM25 results (None if absent)
    vector_rank: int | None = None  # 1-based rank in Vector results (None if absent)


class PruneResult(BaseModel):
    """Token-budgeted context output ready for downstream root-cause synthesis."""

    kept_chunks: list[ScoredChunk] = Field(default_factory=list)
    total_tokens: int = Field(default=0, ge=0)
    dropped_count: int = Field(default=0, ge=0)
    used_llm_filter: bool = False
