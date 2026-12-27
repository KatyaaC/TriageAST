"""
agent/reranker.py — order retrieved advisories by relevance to how the repo
uses the package.

CrossEncoderReranker  BAAI/bge-reranker-base via fastembed (ONNX, CPU-friendly
                      on Colab). Scores (query, advisory) pairs jointly, so
                      "yaml.load called from a route" can beat an advisory
                      that merely repeats the package name more often.
LexicalReranker       deterministic token-overlap fallback for tests/offline.

Reranking only ORDERS candidates. Every version-matched advisory still
reaches the verifier, because dropping one on a low score would be a silent
false negative.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Protocol, Sequence

log = logging.getLogger(__name__)
_TOK = re.compile(r"[a-z0-9_]+")


def advisory_text(payload: dict, max_chars: int = 1500) -> str:
    syms = " ".join(payload.get("symbols", []))
    return f"{payload.get('summary', '')}\n{syms}\n{payload.get('details', '')}"[:max_chars]


class Reranker(Protocol):
    name: str

    def scores(self, query: str, docs: Sequence[str]) -> list[float]: ...


class LexicalReranker:
    name = "lexical"

    def scores(self, query: str, docs: Sequence[str]) -> list[float]:
        q = set(_TOK.findall(query.lower()))
        out = []
        for d in docs:
            toks = _TOK.findall(d.lower())
            if not toks or not q:
                out.append(0.0)
                continue
            hits = sum(1 for t in set(toks) if t in q)
            out.append(hits / math.sqrt(len(q) * math.log(len(toks) + 2)))
        return out


class CrossEncoderReranker:
    def __init__(self, model: str = "BAAI/bge-reranker-base", cache_dir: str | None = None,
                 batch_size: int = 16) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        self._enc = TextCrossEncoder(model_name=model, cache_dir=cache_dir)
        self.batch_size = batch_size
        self.name = model

    def scores(self, query: str, docs: Sequence[str]) -> list[float]:
        if not docs:
            return []
        return [float(s) for s in self._enc.rerank(query, list(docs), batch_size=self.batch_size)]


def get_reranker(settings=None, mode: str | None = None) -> Reranker:
    from common.settings import get_settings
    s = settings or get_settings()
    mode = (mode or s.reranker or "auto").lower()
    if mode == "lexical":
        return LexicalReranker()
    try:
        return CrossEncoderReranker(cache_dir=str(s.model_cache))
    except Exception as e:
        if mode == "bge":
            raise
        log.warning("bge-reranker-base unavailable (%s); using LexicalReranker", e)
        return LexicalReranker()
