"""
eval/metrics.py — pure metric functions (no I/O), unit-tested against
hand-computed values.

Definitions used in the summary table
-------------------------------------
Unit of evaluation: one (repo, advisory) pair that a plain version scanner
reports, i.e. the installed version falls inside the advisory's affected range.
Ground truth: labels.json `exploitable`.

  flagged          baseline flags every alert; CVE-PatchRAG flags the actionable
                   verdicts (reachable / potentially_reachable / needs_review)
  FP               flagged but not exploitable
  FP reduction %   100 * (FP_baseline - FP_system) / FP_baseline
  precision        TP / flagged          recall  TP / exploitable
  NDCG@5           binary gain (exploitable=1), per repo ranking, averaged over
                   repos with >= 2 alerts and >= 1 exploitable one
  citation faithfulness  share of cited advisory ids that were retrieved AND
                   actually affect the installed version of that package
  version faithfulness   share of patches whose target version is a fixed
                   release from advisory metadata that clears every affected range
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Iterable, Sequence


@dataclass
class Confusion:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    @property
    def flagged(self) -> int:
        return self.tp + self.fp

    @property
    def precision(self) -> float:
        return self.tp / self.flagged if self.flagged else 0.0

    @property
    def recall(self) -> float:
        pos = self.tp + self.fn
        return self.tp / pos if pos else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def to_dict(self) -> dict:
        return {**asdict(self), "flagged": self.flagged, "precision": round(self.precision, 4),
                "recall": round(self.recall, 4), "f1": round(self.f1, 4)}


def confusion(pairs: Iterable[tuple[bool, bool]]) -> Confusion:
    """pairs of (predicted_flag, label_exploitable)."""
    c = Confusion()
    for pred, label in pairs:
        if pred and label:
            c.tp += 1
        elif pred and not label:
            c.fp += 1
        elif label:
            c.fn += 1
        else:
            c.tn += 1
    return c


def fp_reduction(baseline: Confusion, system: Confusion) -> float:
    return 100.0 * (baseline.fp - system.fp) / baseline.fp if baseline.fp else 0.0


def alert_reduction(baseline: Confusion, system: Confusion) -> float:
    return 100.0 * (baseline.flagged - system.flagged) / baseline.flagged if baseline.flagged else 0.0


def dcg(gains: Sequence[float], k: int) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains[:k]))


def ndcg_at_k(ranked_gains: Sequence[float], k: int = 5) -> float | None:
    """None when there is nothing relevant to rank (NDCG undefined)."""
    ideal = dcg(sorted(ranked_gains, reverse=True), k)
    return dcg(ranked_gains, k) / ideal if ideal > 0 else None


def mean(xs: Iterable[float | None]) -> float | None:
    vals = [x for x in xs if x is not None]
    return sum(vals) / len(vals) if vals else None


def pct(num: int, den: int) -> float | None:
    return round(100.0 * num / den, 1) if den else None
