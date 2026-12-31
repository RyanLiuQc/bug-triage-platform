r"""LangGraph StateGraph pipeline for automated batch bug triage.

`TriagePipeline` uses `langgraph.graph.StateGraph(TriageState)`:
    START -> extract_query -> retrieve --(conditional)--> prune -> synthesize -> END
                                      \--(0 chunks)----> no_context_fallback -> END
"""
from langgraph.graph import END, START, StateGraph

import json
from typing import Any

from triage.llm.router import LLMRouter
from triage.llm.models import AllProvidersFailedError, LLMRequest, ProviderError, TaskTier
from triage.rag.retriever import HybridRetriever
from triage.rag.pruner import ContextPruner
from triage.graph.models import TriageState, BugReport, RootCauseBrief


class TriagePipeline:
    """5-node LangGraph StateGraph for bug triage."""

    def __init__(self, router: LLMRouter, retriever: HybridRetriever, pruner: ContextPruner) -> None:
        self.router = router
        self.retriever = retriever
        self.pruner = pruner 
        self._compiled: Any = self._build_graph() # compiled StateGraph

    def run(self, bug: BugReport, *, top_k: int = 8, token_budget: int = 1200, strategy: str = "cot") -> RootCauseBrief:
        final_state = self._compiled.invoke({
            "bug": bug, 
            "top_k": top_k,
            "token_budget": token_budget,
            "strategy": strategy
        })
        brief: RootCauseBrief = final_state['brief']

        return brief

    def _extract_query(self, state: TriageState) -> TriageState:
        bug = state["bug"]
        request = LLMRequest(
            prompt=f"Extract key symbols, error names, and search terms for this bug:\n\n{bug.as_text()}",
            system_prompt="Return a concise space-separated code search query only.", 
            max_tokens=128
        )
        try:
            response = self.router.generate(request, tier=TaskTier.FAST)
            query = response.content.strip()
        except (ProviderError, AllProvidersFailedError):
            query = bug.as_text()
        return {"search_query": query}

    def _retrieve(self, state: TriageState) -> TriageState:
        chunks = self.retriever.retrieve(state["search_query"], top_k=state["top_k"])
        return {"retrieved_chunks": chunks}

    def _route_after_retrieve(self, state: TriageState) -> str:
        if state["retrieved_chunks"]:
            return "prune"
        return "no_context" # no retrieved chunks

    def _prune(self, state: TriageState) -> TriageState:
        pruned_chunks = self.pruner.prune(
            bug_report=state["bug"].as_text(), 
            candidates=state["retrieved_chunks"], 
            token_budget=state["token_budget"]
        )
        return {"prune_result": pruned_chunks} 

    def _no_context_fallback(self, state: TriageState) -> TriageState:
        bug = state["bug"]
        brief = RootCauseBrief(
            incident_id=bug.incident_id,
            suspect_files=[],
            root_cause="No relevant code chunks were retrieved from the repository for this incident.",
            suggested_fix="Provide more specific error message, file paths, or stack traces and retry triage.",
            confidence=0.0,
            evidence_chunk_ids=[]
        ) 
        return {"brief": brief}

    def _synthesize(self, state: TriageState) -> TriageState:
        bug = state["bug"]
        kept = state["prune_result"].kept_chunks
        evidence_ids = [scored_chunk.chunk.chunk_id for scored_chunk in kept]
        fallback_files = list(dict.fromkeys(sc.chunk.file_path for sc in kept)) # use dict to remove duplicates, same as using a set, but ordered

        code_context = "\n\n".join(f"# {sc.chunk.chunk_id} (lines {sc.chunk.start_line}-{sc.chunk.end_line})\n{sc.chunk.source}" 
                                   for sc in kept) # relevant code chunks

        request = LLMRequest(
            prompt=f"Bug Report:\n{bug.as_text()}\n\nRelevant Code:\n{code_context}", 
            system_prompt=("Analyze the bug using the provided code. Respond strictly in JSON: "
                '{"suspect_files": ["..."], "root_cause": "...", "suggested_fix": "...", "confidence": 0.0}'
            ),
            response_json=True,
        )

        try:
            response = self.router.generate(request, tier=TaskTier.REASONING)
            data = json.loads(response.content)
            if not isinstance(data, dict):
                raise ValueError("Expected JSON object")

            raw_files = data.get("suspect_files")
            suspect_files = (
                [f for f in raw_files if isinstance(f, str)] 
                if isinstance(raw_files, list) else fallback_files
            )

            raw_conf = data.get("confidence", 0.5) # default value is 0.5
            confidence = (
                max(0.0, min(1.0, float(raw_conf)))
                if isinstance(raw_conf, (int, float))
                else 0.5
            )

            # build the brief
            brief = RootCauseBrief(
                incident_id=bug.incident_id,
                suspect_files=suspect_files,
                root_cause=str(data.get("root_cause", "Unable to determine root cause.")),
                suggested_fix=str(data.get("suggested_fix", "Inspect suspect files manually.")),
                confidence=confidence,
                evidence_chunk_ids=evidence_ids
            )

        except (ProviderError, AllProvidersFailedError, json.JSONDecodeError, ValueError):
            brief = RootCauseBrief(
                incident_id=bug.incident_id,
                suspect_files=fallback_files,
                root_cause="Synthesis failed or returned invalid JSON; inspect retrieved evidence.",
                suggested_fix="Review the suspect files listed in evidence_chunk_ids.",
                confidence=0.2,
                evidence_chunk_ids=evidence_ids
            )
        return {"brief": brief}




    def _build_graph(self) -> Any:
        graph = StateGraph(TriageState)
        graph.add_node("extract_query", self._extract_query)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("prune", self._prune)
        graph.add_node("synthesize", self._synthesize)
        graph.add_node("no_context_fallback", self._no_context_fallback)

        graph.add_edge(START, "extract_query")
        graph.add_edge("extract_query", "retrieve")
        graph.add_conditional_edges("retrieve", self._route_after_retrieve, {"prune": "prune", "no_context": "no_context_fallback"}) 
        # route fct has the condition for which edge to follow
        # key = fct's output, value = a TriageState (node)

        graph.add_edge("prune", "synthesize")
        graph.add_edge("synthesize", END)
        graph.add_edge("no_context_fallback", END)

        return graph.compile()


