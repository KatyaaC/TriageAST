# TriageAST

Reachability-aware vulnerability triage for Python repositories. A plain dependency scanner reports every advisory whose version range matches; **TriageAST** checks whether the vulnerable code is actually reachable from your entry points, explains why with a call-path trace, and proposes an upgrade diff whose versions and citations are verified against advisory metadata.

```text
repo ─▶ Tree-sitter AST ─▶ NetworkX call graph ────────────────────────┐
     ─▶ requirements / pyproject / lockfiles ─▶ import→PyPI mapping ───┤
                                                                       ▼
OSV / GHSA / NVD ─▶ alias dedupe ─▶ symbol extraction ─▶ Qdrant (BM25 + dense)
                                                                       │
                                                                       ▼
LangGraph: rewrite (Gemini) ─▶ retrieve + rerank (bge) ─▶ verify reachability ─▶ patch + guardrail
                                                                       │
                                                                       ▼
                                                        FastAPI /triage  ·  eval/ benchmark
```

| Step | Module | What it does |
|---|---|---|
| 1 | `analyzer/call_graph.py` | Tree-sitter → call graph; aliases, re-exports, `self.` calls, callbacks; entry points from routes, tasks, `__main__` |
| 2 | `analyzer/dependencies.py` | requirements (hashes, markers, `-r/-c`), PEP 621/735, Poetry, Pipfile, setup.cfg, poetry/uv/pdm/Pipfile locks; import → distribution |
| 3 | `ingestion/` | OSV/PyPA/GHSA loader, union-find alias dedupe, tiered symbols (`ecosystem_specific.imports` → text → fix-commit diffs → LLM), checkpointed hybrid index |
| 4 | `agent/` | LangGraph triage: `gemini-3.5-flash-lite` (deterministic mock offline), exhaustive version gate + reranked retrieval, reachability verdicts, guardrailed patch generation |
| 5 | `api/` | FastAPI `/triage` (path or hardened https Git clone), `/search`, `/advisories/{id}` |
| 6 | `eval/` | Labeled benchmark: plain scanner vs TriageAST |

## Quickstart (Google Colab)

Open `notebooks/colab_quickstart.ipynb`. Qdrant runs in local persistent mode on Google Drive; Gemini reads `GEMINI_API_KEY` from Colab Secrets (without it the agent uses a deterministic mock). The API runs inside the notebook kernel so it shares the single Drive-backed Qdrant client.

```bash
pip install -r requirements.txt
python -m pytest -q                                   # fully offline
python -m eval.run_eval                               # offline benchmark (mock LLM)
python -m agent.triage tests/fixtures/vuln_app --llm mock --reranker lexical --embedder hashing
```

## Benchmark Results

Evaluated across **10 labeled repositories** pinned to real vulnerable releases of PyYAML, requests, Jinja2, and FastAPI (26 version-matched alerts, 9 truly exploitable; benchmark hash `3ca1d13a1e141b95`), each hand-labeled against the advisory's documented trigger (`eval/benchmark/README.md`). Advisories come from a pinned PyPA snapshot so numbers are reproducible.

### Live run (`gemini-3.5-flash-lite` + `BAAI/bge-reranker-base`)

| System | Flagged | FP | FN | FP Reduction | Precision | Recall | NDCG@5 | Citation Faithfulness | Version Faithfulness |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain version scanner (baseline) | 26 | 17 | 0 | — | 34.6% | 100.0% | 0.881 | — | — |
| **TriageAST (default)** | **21** | **12** | **0** | **29.4%** | **42.9%** | **100.0%** | **0.884** | **100.0%** | **100.0%** |
| TriageAST (aggressive) | 11 | 4 | 2 | 76.5% | 63.6% | 77.8% | 0.884 | 100.0% | 100.0% |
| TriageAST (reachable-only) | 8 | 3 | 4 | 82.4% | 62.5% | 55.6% | 0.884 | 100.0% | 100.0% |

### Offline run (`MockLLM` + lexical reranker)

| System | Flagged | FP | FN | FP Reduction | Precision | Recall | NDCG@5 | Citation Faithfulness | Version Faithfulness |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain version scanner (baseline) | 26 | 17 | 0 | — | 34.6% | 100.0% | 0.881 | — | — |
| TriageAST | 22 | 13 | 0 | 23.5% | 40.9% | 100.0% | 0.989 | 100.0% | 100.0% |
| TriageAST (aggressive) | 21 | 12 | 0 | 29.4% | 42.9% | 100.0% | 0.989 | 100.0% | 100.0% |
| TriageAST (reachable-only) | 3 | 0 | 6 | 100.0% | 100.0% | 33.3% | 0.989 | 100.0% | 100.0% |

- **Adversarial guardrail stress test:** Caught 40 violations across 10 patches, lifting citation faithfulness from `50.0% → 100.0%` and version faithfulness from `0.0% → 100.0%`.
- **Remaining false positives:** Primarily advisories whose trigger lives outside Python call sites (Jinja template filters, FastAPI form parsing, proxy configuration). Live Gemini symbol extraction improved default FP reduction from 23.5% to 29.4% (42.9% precision) with 0 missed vulnerabilities.

Advisory data: PyPA Advisory Database and GitHub Advisory Database (CC-BY 4.0).
