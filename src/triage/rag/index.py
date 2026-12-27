"""Local in-memory BM25 lexical index and dense vector store over CodeChunks."""

from abc import ABC, abstractmethod
import hashlib
import os
import re

from google import genai
import numpy as np
from numpy.typing import NDArray
from rank_bm25 import BM25Okapi

from triage.rag.models import CodeChunk

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+")
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def tokenize_code(text: str) -> list[str]:
    """Split code identifiers (`snake_case` and `CamelCase`) into lowercase lexical tokens."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        expanded = _CAMEL_RE.sub("_", raw)
        for part in expanded.lower().split("_"):
            if part:
                tokens.append(part)
        if "_" in raw or any(c.isupper() for c in raw[1:]):
            tokens.append(raw.lower())
    return tokens


class Embedder(ABC):
    """Interface for dense text/code embedding backends."""

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> NDArray[np.float32]:
        """Return an L2-normalized `(len(texts), dim)` float32 embedding matrix."""
        raise NotImplementedError()


class HashEmbedder(Embedder):
    """Deterministic feature-hashing embedder for fast offline tests & zero-key runs."""

    def __init__(self, dim: int = 256) -> None:
        self._dim = dim

    def embed_texts(self, texts: list[str]) -> NDArray[np.float32]:
        matrix = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            for tok in tokenize_code(text):
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(digest, "little")
                col = val % self._dim
                sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
                matrix[row_idx, col] += sign
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return (matrix / norms).astype(np.float32)


class GeminiEmbedder(Embedder):
    """Live dense embedder backed by Google `gemini-embedding-001`."""

    def __init__(
        self,
        model_name: str = "gemini-embedding-001",
        api_key: str | None = None,
    ) -> None:
        resolved_key = api_key or os.getenv("GEMINI_API_KEY")
        if not resolved_key:
            raise ValueError("GEMINI_API_KEY must be passed or set in environment.")
        self._model_name = model_name
        self._client = genai.Client(api_key=resolved_key)

    def embed_texts(self, texts: list[str]) -> NDArray[np.float32]:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        resp = self._client.models.embed_content(
            model=self._model_name,
            contents=list(texts),
        )
        embeddings = resp.embeddings or []
        rows = [emb.values or [] for emb in embeddings]
        matrix = np.asarray(rows, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return (matrix / norms).astype(np.float32)


class CodeIndex:
    """Dual BM25 + Vector search index over AST CodeChunks."""

    def __init__(self, chunks: list[CodeChunk], embedder: Embedder | None = None) -> None:
        if not chunks:
            raise ValueError("CodeIndex requires at least one CodeChunk.")
        self._chunks = list(chunks)
        self._embedder = embedder or HashEmbedder()

        corpus_texts = [
            f"{c.file_path} {c.symbol_name}\n{c.source}" for c in self._chunks
        ]
        tokenized_corpus = [tokenize_code(doc) or ["empty"] for doc in corpus_texts]
        self._bm25 = BM25Okapi(tokenized_corpus)
        self._vectors: NDArray[np.float32] = self._embedder.embed_texts(corpus_texts)

    @property
    def chunks(self) -> list[CodeChunk]:
        return list(self._chunks)

    def bm25_search(self, query: str, top_k: int = 10) -> list[tuple[CodeChunk, float]]:
        """Return up to `top_k` `(CodeChunk, bm25_score)` pairs with positive lexical overlap."""
        q_tokens = tokenize_code(query)
        if not q_tokens or top_k <= 0:
            return []
        scores = self._bm25.get_scores(q_tokens)
        ranked_indices = np.argsort(scores)[::-1]
        results: list[tuple[CodeChunk, float]] = []
        for idx in ranked_indices[:top_k]:
            score = float(scores[int(idx)])
            if score <= 0.0:
                break
            results.append((self._chunks[int(idx)], score))
        return results # list of (chunk, score)

    def vector_search(self, query: str, top_k: int = 10) -> list[tuple[CodeChunk, float]]:
        """Return up to `top_k` `(CodeChunk, cosine_similarity)` pairs sorted best-first."""
        if not query.strip() or top_k <= 0:
            return []
        q_vec = self._embedder.embed_texts([query])[0]
        sims = self._vectors @ q_vec
        ranked_indices = np.argsort(sims)[::-1]
        return [
            (self._chunks[int(idx)], float(sims[int(idx)]))
            for idx in ranked_indices[:top_k]
        ]
