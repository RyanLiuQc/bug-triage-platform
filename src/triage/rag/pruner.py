"""Token-budgeted context pruner with FAST-tier LLM filtering and deterministic fallback.

`ContextPruner` filters candidate `ScoredChunk`s via `LLMRouter` (`TaskTier.FAST`)
and pack surviving chunks under `token_budget`, degrading gracefully to default top_k chunks if the LLM fails.
"""
import json

from triage.llm.router import LLMRouter
from triage.llm.models import LLMRequest, TaskTier, ProviderError, AllProvidersFailedError
from triage.rag.models import PruneResult, ScoredChunk

class ContextPruner:
    """Filter noisy chunks with TaskTier.FAST and enforce token_budget."""
    # fast LLM provider, retriever (inputted as a prompt to the fast provider)

    def __init__(self, router: LLMRouter | None = None) -> None:
        self.router = router

    def prune(self, bug_report: str, candidates: list[ScoredChunk], token_budget: int = 1200) -> PruneResult:
        if not candidates or token_budget <= 0:
            return PruneResult(
                kept_chunks=[], 
                total_tokens=0, 
                dropped_count=0, 
                used_llm_filter=False)
        
        surviving = candidates
        used_llm_filter = False

        # llm filter out irrelevant chunks, default to all chunks if llm error
        if self.router is not None:
            # first few line of every candidate chunk (method/class/function)
            previews = "\n\n".join(f"ID: {c.chunk.chunk_id} | Symbol: {c.chunk.symbol_name}\n"
                + "\n".join(c.chunk.source.splitlines()[:5])
                for c in candidates
            )
            system_prompt = (
                'Select only code chunks relevant to diagnosing the bug. '
                'Respond strictly in JSON: {"relevant_ids": ["<chunk_id>", ...]}'  
            )
            prompt=f"Bug report:\n{bug_report}\n\nCandidates:\n{previews}"

            request = LLMRequest(
                prompt=prompt,
                system_prompt=system_prompt,
                max_tokens=256,
                response_json=True
            )
            try:
                response = self.router.generate(request, tier=TaskTier.FAST)

                # validate data
                data = json.loads(response.content)
                raw_ids = data.get("relevant_ids") if isinstance(data, dict) else None


                if isinstance(raw_ids, list):
                    keep_ids = {chunk_id for chunk_id in raw_ids if isinstance(chunk_id, str)} # verify chunk is a string
                    matched = [c for c in candidates if c.chunk.chunk_id in keep_ids]

                    if matched:
                        surviving = matched
                        used_llm_filter = True
            except (ProviderError, AllProvidersFailedError, json.JSONDecodeError):
                pass

        # greddy token-budget packing (skip oversized chunks, keep checking smaller ones)
        kept: list[ScoredChunk] = []
        total_tokens = 0

        for scored_chunks in surviving:
            cost = scored_chunks.chunk.estimated_tokens
            if total_tokens + cost <= token_budget:
                kept.append(scored_chunks)
                total_tokens += cost
        return PruneResult(
            kept_chunks=kept, 
            total_tokens=total_tokens, 
            dropped_count=len(candidates)-len(kept),
            used_llm_filter=used_llm_filter
            )



            