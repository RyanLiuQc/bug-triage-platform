"""Hybrid (BM25 + Dense Vector) code retriever using Reciprocal Rank Fusion (RRF).

`HybridRetriever` fuses `CodeIndex.bm25_search` and `CodeIndex.vector_search`
into a single ranked list of `ScoredChunk` objects.
"""

from triage.rag.index import CodeIndex
from triage.rag.models import ScoredChunk

class HybridRetriever:
    """Fuse BM25 and Vector rankings using Reciprocal Rank Fusion (RRF)."""

    def __init__(
            self, 
            index: CodeIndex, 
            rrf_k: int = 60, # reciprocal rank fusion's smoothing constant k
            bm25_weight: float = 1.0, 
            vector_weight: float = 1.0) -> None:
        if rrf_k < 0:
            raise ValueError("rrf_k must be >=0")
        self.index = index
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight

    def retrieve(self, query: str, top_k: int = 8) -> list[ScoredChunk]:
        if top_k <= 0 or not query.strip():
            return []
        
        candidate_k = max(top_k * 2, 10)
        bm25_hits = self.index.bm25_search(query, candidate_k)
        vector_hits = self.index.vector_search(query, candidate_k)

        # deduplicate
        by_id: dict[str, ScoredChunk] = {}

        # compute score(d) = w25/(k+rank25) + w_vector/(k+rank_vector)
        for rank, (chunk, _raw_score) in enumerate(bm25_hits, start=1): # start at 1 but does not skip index 0, just a shift
            bm25_rrf_term = self.bm25_weight / (self.rrf_k + rank)

            by_id[chunk.chunk_id] = ScoredChunk(
                chunk=chunk,
                score=bm25_rrf_term,
                bm25_rank=rank,
                vector_rank=None
            )

        # raw_score is the score of chunk compared to query
        # in vector's retriever, it's cosine similarity
        # in bm25, it's word appearance, frequency, etc
        for rank, (chunk, _raw_score) in enumerate(vector_hits, start=1):
            vector_rrf_term = self.vector_weight / (self.rrf_k + rank)

            if chunk.chunk_id in by_id:
                existing = by_id[chunk.chunk_id]
                existing.score += vector_rrf_term
                existing.vector_rank = rank
            else:
                by_id[chunk.chunk_id] = ScoredChunk(
                    chunk=chunk,
                    score=vector_rrf_term,
                    bm25_rank=None,
                    vector_rank=rank
                )
        return sorted(by_id.values(), key=lambda scored_chunk: scored_chunk.score, reverse=True)[:top_k]