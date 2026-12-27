# CVE-PatchRAG evaluation (2026-12-21T13:32:56+00:00)

10 repos · 26 version-matched alerts · 9 exploitable · LLM `mock` · reranker `lexical` · benchmark hash `3ca1d13a1e141b95`

| System | Flagged | FP | FN | FP reduction % | Precision % | Recall % | NDCG@5 | Citation faithfulness % | Version faithfulness % |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 26 | 17 | 0 | n/a | 34.6 | 100.0 | 0.881 | n/a | n/a |
| cve-patchrag | 22 | 13 | 0 | 23.5 | 40.9 | 100.0 | 0.989 | 100.0 | 100.0 |
| cve-patchrag-aggressive | 21 | 12 | 0 | 29.4 | 42.9 | 100.0 | 0.989 | 100.0 | 100.0 |
| cve-patchrag-reachable-only | 3 | 0 | 6 | 100.0 | 100.0 | 33.3 | 0.989 | 100.0 | 100.0 |

**Guardrail stress test** (adversarial LLM inventing versions and CVE ids): citation faithfulness 50.0% → 100.0%, version faithfulness 0.0% → 100.0% (40 violations caught across 10 patches).

Definitions: see `eval/metrics.py`. FP reduction is relative to the baseline's false positives; NDCG@5 averages repos with ≥2 alerts and ≥1 exploitable one; faithfulness is n/a for the baseline, which produces no remediation text.
