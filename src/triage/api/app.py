"""FastAPI application factory with REST batch triage and SSE streaming copilot.

`create_app(pipeline, store, router, retriever) -> FastAPI`:
  - GET  /health
  - POST /incidents/batch
  - GET  /incidents/{incident_id}
  - POST /incidents/{incident_id}/chat  (SSE StreamingResponse)
"""

from collections.abc import Iterator
import json
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from triage.graph.store import IncidentStore
from triage.graph.triage_graph import TriagePipeline
from triage.graph.models import RootCauseBrief
from triage.llm.router import LLMRouter
from triage.llm.models import AllProvidersFailedError, LLMRequest, ProviderError, TaskTier
from triage.rag.retriever import HybridRetriever

from triage.api.schemas import HealthResponse, BatchTriageRequest, BatchTriageResponse, IncidentDetailResponse, ChatRequest

def create_app(
    pipeline: TriagePipeline, # like dependency injection
    store: IncidentStore,
    router: LLMRouter,
    retriever: HybridRetriever,
) -> FastAPI:
    """Wire FastAPI routes with injected pipeline, store, router, and retriever."""

    app = FastAPI(title="Incident & Bug-Triage Platform")

    # chunk_id: chunk dictionary
    chunk_by_id = {chunk.chunk_id: chunk for chunk in retriever.index.chunks}

    @app.get("/health", response_model=HealthResponse)
    def get_health() -> HealthResponse: 
        # if successfully return a health response, the status is ok. it will raise HTTP 500 by itself otherwise if server is not reached.
        return HealthResponse(status='ok', incident_count=len(store.list_ids()))

    @app.post("/incidents/batch", response_model=BatchTriageResponse)
    def find_bug_root_cause(payload: BatchTriageRequest) -> BatchTriageResponse:
        briefs: list[RootCauseBrief] = []
        for bug in payload.bugs:
            brief = pipeline.run(
                bug, 
                top_k=payload.top_k,
                token_budget=payload.token_budget,
            )

            store.save(bug, brief, [chunk_by_id[chunk_id] for chunk_id in brief.evidence_chunk_ids if chunk_id in chunk_by_id])
            briefs.append(brief)
        
        return BatchTriageResponse(briefs=briefs, metrics=router.get_metrics())

    @app.get("/incidents/{incident_id}", response_model=IncidentDetailResponse)
    def get_incident_detail(incident_id: str) -> IncidentDetailResponse:
        incident = store.get(incident_id)
        if incident:
            bug_report, brief, code_chunks = incident
            return IncidentDetailResponse(bug=bug_report, brief=brief, evidence_chunks=code_chunks)
        else:
            raise HTTPException(status_code=404, detail=f"Incident with incident_id {incident_id} not found")

    @app.post("/incidents/{incident_id}/chat")
    def chat(payload: ChatRequest, incident_id: str) -> StreamingResponse:
        incident = store.get(incident_id)
        if not incident:
            raise HTTPException(status_code=404, detail=f"Incident with incident_id {incident_id} not found")

        # unpack incident
        bug, brief, chunks = incident

        # relevant chunks from question
        question_retrieved_chunks = [scored_chunk.chunk for scored_chunk in retriever.retrieve(payload.question, payload.top_k)]

        combined_chunks_id = {c.chunk_id: c for c in chunks + question_retrieved_chunks}
        citation_ids = list(combined_chunks_id.keys())

        code_context = "\n\n".join(
             f"# {c.chunk_id} (lines {c.start_line}-{c.end_line})\n{c.source}" 
            for c in combined_chunks_id.values()
        )

        request = LLMRequest(prompt=(
            f"Incident:\n{bug.as_text()}\n\n"
            f"Triage Summary:\nRoot cause: {brief.root_cause}\nSuggested fix: {brief.suggested_fix}\n\n"
            f"Code Evidence:\n{code_context}\n\n"
            f"Engineer Question: {payload.question}"
            ),
            system_prompt="You are a debugging copilot. Answer concisely using the provided incident and code evidence."
        )

        def event_stream() -> Iterator[str]:
            try:
                for token in router.stream(request, tier=TaskTier.REASONING):
                    # \n\n is double new line SSE frame delimiter
                    # tells https browsers a single event is complete and ready to flush
                    yield f"data: {json.dumps({'token': token})}\n\n" 
                yield f"data: {json.dumps({'done': True, 'citations': citation_ids})}\n\n"

            except (ProviderError, AllProvidersFailedError) as exc:
                yield f"data: {json.dumps({'error': str(exc)})}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return app

