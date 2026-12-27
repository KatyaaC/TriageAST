"""
ingestion/embedder.py — dense + sparse encoders behind one small interface.

FastEmbedEmbedder (default, Colab):
    dense  BAAI/bge-small-en-v1.5   384-d, ONNX, ~130 MB, fast on Colab CPU
    sparse Qdrant/bm25              term weights; Qdrant applies IDF server-side
                                    (Modifier.IDF), so the index stays
                                    correct as the corpus grows: no refit.
HashingEmbedder (tests / offline):
    deterministic, zero downloads; good enough to test exact-term behaviour.

Swapping the dense model changes `name`, which invalidates the ingestion
checkpoint, because vectors from two models must never share a collection.
"""

from __future__ import annotations

import math
import re
import zlib
from typing import Protocol, Sequence

SparseVec = tuple[list[int], list[float]]


class Embedder(Protocol):
    name: str
    dense_dim: int

    def dense(self, texts: Sequence[str]) -> list[list[float]]: ...
    def sparse(self, texts: Sequence[str]) -> list[SparseVec]: ...
    def dense_query(self, text: str) -> list[float]: ...
    def sparse_query(self, text: str) -> SparseVec: ...


class FastEmbedEmbedder:
    def __init__(self, dense_model: str = "BAAI/bge-small-en-v1.5",
                 sparse_model: str = "Qdrant/bm25", cache_dir: str | None = None,
                 threads: int | None = None, batch_size: int = 32) -> None:
        from fastembed import SparseTextEmbedding, TextEmbedding

        self._dense = TextEmbedding(dense_model, cache_dir=cache_dir, threads=threads)
        self._sparse = SparseTextEmbedding(sparse_model, cache_dir=cache_dir, threads=threads)
        self.batch_size = batch_size
        self.dense_dim = len(next(iter(self._dense.embed(["probe"]))))
        self.name = f"{dense_model}|{sparse_model}"

    def dense(self, texts: Sequence[str]) -> list[list[float]]:
        return [v.tolist() for v in self._dense.embed(list(texts), batch_size=self.batch_size)]

    def sparse(self, texts: Sequence[str]) -> list[SparseVec]:
        return [(e.indices.tolist(), e.values.tolist())
                for e in self._sparse.embed(list(texts), batch_size=self.batch_size)]

    def dense_query(self, text: str) -> list[float]:
        return next(iter(self._dense.query_embed(text))).tolist()

    def sparse_query(self, text: str) -> SparseVec:
        e = next(iter(self._sparse.query_embed(text)))
        return e.indices.tolist(), e.values.tolist()


_TOKEN = re.compile(r"[a-z0-9]+")


class HashingEmbedder:
    """Feature-hashing stand-in for tests. Sparse = raw term frequencies on
    crc32 buckets (Qdrant's IDF modifier turns that into TF-IDF); dense =
    L2-normalised hashed bag of words."""

    def __init__(self, dim: int = 128) -> None:
        self.dense_dim = dim
        self.name = f"hashing-{dim}"

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return _TOKEN.findall(text.lower())

    def _sparse_one(self, text: str) -> SparseVec:
        counts: dict[int, float] = {}
        for t in self._tokens(text):
            idx = zlib.crc32(t.encode()) & 0x7FFFFFFF
            counts[idx] = counts.get(idx, 0.0) + 1.0
        idxs = sorted(counts)
        return idxs, [counts[i] for i in idxs]

    def _dense_one(self, text: str) -> list[float]:
        v = [0.0] * self.dense_dim
        for t in self._tokens(text):
            h = zlib.crc32(t.encode())
            v[h % self.dense_dim] += 1.0 if (h >> 31) & 1 else -1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def dense(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._dense_one(t) for t in texts]

    def sparse(self, texts: Sequence[str]) -> list[SparseVec]:
        return [self._sparse_one(t) for t in texts]

    def dense_query(self, text: str) -> list[float]:
        return self._dense_one(text)

    def sparse_query(self, text: str) -> SparseVec:
        idxs, _ = self._sparse_one(text)
        return idxs, [1.0] * len(idxs)      # query side: presence only, like BM25
