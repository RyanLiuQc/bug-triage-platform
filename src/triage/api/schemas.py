"""Typed Pydantic HTTP request and response schemas for the FastAPI layer."""

from pydantic import BaseModel, Field

from triage.graph.models import BugReport, RootCauseBrief
from triage.llm.models import RouterMetrics
from triage.rag.models import CodeChunk


class HealthResponse(BaseModel):
    """Service health and persisted incident count."""

    status: str = "ok"
    incident_count: int = Field(default=0, ge=0)


class BatchTriageRequest(BaseModel): # payload == RequestDto
    """Request payload for POST /incidents/batch."""

    bugs: list[BugReport] = Field(min_length=1)
    top_k: int = Field(default=8, ge=1, le=50)
    token_budget: int = Field(default=1200, ge=100, le=16000)


class BatchTriageResponse(BaseModel):
    """Response payload for POST /incidents/batch."""

    briefs: list[RootCauseBrief]
    metrics: RouterMetrics


class IncidentDetailResponse(BaseModel):
    """Response payload for GET /incidents/{incident_id}."""

    bug: BugReport
    brief: RootCauseBrief
    evidence_chunks: list[CodeChunk]


class ChatRequest(BaseModel):
    """Request payload for POST /incidents/{incident_id}/chat."""

    question: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=0, le=20)
