"""
eval/run_eval.py — plain version scanner vs. CVE-PatchRAG on the labeled benchmark.

    python -m eval.run_eval                      # mock LLM, offline, writes to results dir
    python -m eval.run_eval --llm gemini         # Gemini 2.5 Flash (GEMINI_API_KEY)
    python -m eval.run_eval --out /content/drive/MyDrive/CVE-PatchRAG/eval_results

In a notebook, call run_evaluation(...) instead (it can reuse the kernel's
shared Qdrant client; a subprocess could not open a Drive-locked folder).

Outputs (in <out>/<timestamp>/ and mirrored to <out>/latest/):
  summary.json   every number + run metadata (LLM, reranker, benchmark hash)
  summary.csv    the headline table, one row per system
  per_alert.csv  every (repo, advisory) decision with label and evidence
  summary.md     README-ready markdown table with metric definitions

Variants:
  baseline                  plain version scanner (flags every version match)
  cve-patchrag              conservative: only curated/qualified/corroborated symbols suppress (τ=0.8)
  cve-patchrag-aggressive   any symbol incl. LLM-only may suppress (τ=0.4); trades recall for precision
  cve-patchrag-reachable-only   derived: flag only the REACHABLE verdict (precision-max view)
plus a guardrail stress test with an adversarial LLM that hallucinates
versions and citations, measured before and after the guardrail.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import platform
import shutil
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from agent.guardrail import allowed_targets
from agent.llm import MockLLM, RemediationOut, TriageLLM, get_llm
from agent.models import ACTIONABLE, PRIORITY, Verdict
from agent.nodes import version_status
from agent.reranker import Reranker, get_reranker
from agent.triage import RepoReport, TriageEngine
from analyzer.dependencies import TargetEnv, parse_dependencies
from eval.metrics import (Confusion, alert_reduction, confusion, fp_reduction, mean, ndcg_at_k, pct)
from ingestion.indexer import AdvisoryIndex, canonical_id

log = logging.getLogger("eval")

ROOT = Path(__file__).resolve().parent.parent
BENCHMARK = ROOT / "eval" / "benchmark"
ADVISORY_SNAPSHOT = ROOT / "tests" / "fixtures" / "agent_osv"
SEVERITY_RANK = {"CRITICAL": 4, "HIGH": 3, "MODERATE": 2, "MEDIUM": 2, "LOW": 1}


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

@dataclass
class Alert:
    repo: str
    package: str
    version: str | None
    advisory_id: str
    all_ids: list[str]
    severity: str | None
    label: bool
    why: str
    payload: dict = field(default_factory=dict, repr=False)


@dataclass
class Decision:
    alert: Alert
    verdict: str
    flagged: bool
    rank_key: tuple
    reason: str
    evidence: str


@dataclass
class VariantResult:
    name: str
    confusion: Confusion
    ndcg5: float | None
    citation_faithfulness: float | None = None
    version_faithfulness: float | None = None
    decisions: list[Decision] = field(default_factory=list)
    reports: list[RepoReport] = field(default_factory=list)


class LabelError(ValueError):
    pass


def benchmark_repos(root: Path = BENCHMARK) -> list[Path]:
    return sorted(p for p in root.iterdir() if (p / "labels.json").is_file())


def dataset_hash(paths: Iterable[Path]) -> str:
    h = hashlib.sha256()
    for base in paths:
        for f in sorted(base.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                h.update(str(f.relative_to(base)).encode())
                h.update(f.read_bytes())
    return h.hexdigest()[:16]


def build_snapshot_index(embedder=None) -> AdvisoryIndex:
    """Pinned advisory snapshot in an in-memory collection: same numbers on
    every run, whatever OSV publishes tomorrow."""
    from qdrant_client import QdrantClient
    from ingestion.embedder import HashingEmbedder
    from ingestion.pipeline import prepare

    advisories, _ = prepare([str(ADVISORY_SNAPSHOT)])
    idx = AdvisoryIndex(QdrantClient(":memory:"), "eval-snapshot", embedder or HashingEmbedder())
    idx.ensure_collection(recreate=True)
    idx.bulk_load(advisories)
    return idx


def baseline_alerts(repo: Path, index: AdvisoryIndex, target_python: str = "3.11") -> list[Alert]:
    """Exactly what a plain version scanner (pip-audit style) reports."""
    from agent.models import DependencyAlert

    labels = json.loads((repo / "labels.json").read_text())
    by_id = {canonical_id(k): (k, v) for k, v in labels.items()}
    deps = parse_dependencies(repo, TargetEnv(python_version=target_python))
    alerts, used, missing = [], set(), []
    for dep in sorted(deps.runtime(), key=lambda d: d.name):
        probe = DependencyAlert(dep.name, dep.display_name, dep.resolved_version, dep.specifier,
                                dep.confidence, sorted(dep.groups), [], [], [])
        for p in sorted(index.by_package(dep.name), key=lambda p: p["id"]):
            if version_status(probe, p) == "not_affected":
                continue
            hit = next((by_id[canonical_id(i)] for i in p["all_ids"] if canonical_id(i) in by_id), None)
            if hit is None:
                missing.append(f"{repo.name}: {p['id']} ({dep.display_name} {dep.resolved_version})")
                continue
            used.add(hit[0])
            alerts.append(Alert(repo.name, dep.name, dep.resolved_version, p["id"], p["all_ids"],
                                p.get("severity"), bool(hit[1]["exploitable"]), hit[1]["why"], p))
    stale = sorted(set(labels) - used)
    if missing or stale:
        raise LabelError("labels out of sync with the advisory snapshot:\n"
                         + "\n".join([f"  unlabeled alert {m}" for m in missing]
                                     + [f"  {repo.name}: label {s} matches no alert" for s in stale]))
    return alerts


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #

def _ndcg(decisions: list[Decision]) -> float | None:
    per_repo: dict[str, list[Decision]] = {}
    for d in decisions:
        per_repo.setdefault(d.alert.repo, []).append(d)
    scores = []
    for ds in per_repo.values():
        if len(ds) < 2:
            continue
        ranked = sorted(ds, key=lambda d: d.rank_key)
        scores.append(ndcg_at_k([1.0 if d.alert.label else 0.0 for d in ranked], 5))
    return mean(scores)


def score_baseline(alerts: list[Alert]) -> VariantResult:
    decisions = [Decision(a, "version_match", True,
                          (-SEVERITY_RANK.get((a.severity or "").upper(), 0), a.advisory_id),
                          "installed version inside affected range", "") for a in alerts]
    return VariantResult("baseline", confusion((True, a.label) for a in alerts), _ndcg(decisions),
                         decisions=decisions)


def _finding_index(report: RepoReport) -> dict[str, tuple]:
    out = {}
    for p in report.packages:
        for f in p.findings:
            for i in f.all_ids:
                out[canonical_id(i)] = (f, p)
    return out


def _evidence(f) -> str:
    for c in f.symbol_checks:
        if c.path:
            return " | ".join(h.strip() for h in c.path)
    syms = [f"{c.symbol}[{c.source}:{c.match}]" for c in f.symbol_checks]
    return ", ".join(syms)


def score_system(name: str, alerts: list[Alert], reports: dict[str, RepoReport],
                 flag_verdicts=ACTIONABLE) -> VariantResult:
    decisions = []
    for a in alerts:
        idx = _finding_index(reports[a.repo])
        f, _ = next((idx[canonical_id(i)] for i in a.all_ids if canonical_id(i) in idx), (None, None))
        if f is None:     # should not happen: engine and baseline share the index
            decisions.append(Decision(a, "missing", True, (99, a.advisory_id), "no finding", ""))
            continue
        decisions.append(Decision(a, f.verdict.value, f.verdict in flag_verdicts,
                                  (PRIORITY[f.verdict], -f.relevance, a.advisory_id),
                                  f.reason, _evidence(f)))
    res = VariantResult(name, confusion((d.flagged, d.alert.label) for d in decisions),
                        _ndcg(decisions), decisions=decisions, reports=list(reports.values()))
    res.citation_faithfulness, res.version_faithfulness = faithfulness(alerts, reports.values())
    return res


def faithfulness(alerts: list[Alert], reports: Iterable[RepoReport], pre_guardrail: bool = False
                 ) -> tuple[float | None, float | None]:
    """Citations: every cited id must be a version-matched advisory of that
    repo+package. Versions: the target must equal a safe upgrade recomputed
    HERE from raw advisory metadata (not the agent's own allowed list), or be
    None when no release fixes everything."""
    groups: dict[tuple[str, str], list[Alert]] = {}
    for a in alerts:
        groups.setdefault((a.repo, a.package), []).append(a)
    cites_ok = cites = ver_ok = vers = 0
    for r in reports:
        repo = Path(r.repo).name
        for p in r.packages:
            if not p.patch:
                continue
            grp = groups.get((repo, p.alert.package), [])
            ok_ids = {canonical_id(i) for a in grp for i in a.all_ids}
            cited = p.patch.guardrail.llm_citations if pre_guardrail else p.patch.citations
            cites += len(cited)
            cites_ok += sum(canonical_id(c) in ok_ids for c in cited)
            truth = allowed_targets(p.alert.version, [a.payload for a in grp], p.alert.package).allowed
            target = p.patch.guardrail.llm_version if pre_guardrail else p.patch.target_version
            vers += 1
            ver_ok += (target in truth) if truth else (target is None)
    return pct(cites_ok, cites), pct(ver_ok, vers)


# --------------------------------------------------------------------------- #
# Guardrail stress test
# --------------------------------------------------------------------------- #

class AdversarialLLM(MockLLM):
    """Hallucinates on purpose: a version that was never released, a fabricated
    CVE next to a real one, and an invented 'fixed in' version in the prose."""

    name = "adversarial"

    def remediate(self, package, current, findings, allowed_versions) -> RemediationOut:
        real = findings[0]["advisory_id"] if findings else "CVE-2099-0002"
        return RemediationOut(
            target_version="99.9.9",
            rationale=f"Upgrade {package} to 99.9.9; [{real}] and [CVE-2099-0001] were fixed in 0.0.1.post7.",
            citations=[real, "CVE-2099-0001"])


def guardrail_stress(alerts: list[Alert], index: AdvisoryIndex, reranker: Reranker,
                     repos: list[Path]) -> dict:
    engine = TriageEngine(index, AdversarialLLM(), reranker)
    reports = [engine.analyze(r) for r in repos]
    pre_c, pre_v = faithfulness(alerts, reports, pre_guardrail=True)
    post_c, post_v = faithfulness(alerts, reports)
    patches = [p.patch for r in reports for p in r.packages if p.patch]
    return {"patches": len(patches),
            "violations_caught": sum(len(p.guardrail.violations) for p in patches),
            "citation_faithfulness_pre_pct": pre_c, "citation_faithfulness_post_pct": post_c,
            "version_faithfulness_pre_pct": pre_v, "version_faithfulness_post_pct": post_v}


# --------------------------------------------------------------------------- #
# Orchestration + outputs
# --------------------------------------------------------------------------- #

def _row(v: VariantResult, base: Confusion) -> dict:
    c = v.confusion
    return {
        "system": v.name, "alerts_flagged": c.flagged, "tp": c.tp, "fp": c.fp, "fn": c.fn, "tn": c.tn,
        "fp_reduction_pct": None if v.name == "baseline" else round(fp_reduction(base, c), 1),
        "alert_reduction_pct": None if v.name == "baseline" else round(alert_reduction(base, c), 1),
        "precision_pct": round(100 * c.precision, 1), "recall_pct": round(100 * c.recall, 1),
        "f1_pct": round(100 * c.f1, 1),
        "ndcg_at_5": None if v.ndcg5 is None else round(v.ndcg5, 3),
        "citation_faithfulness_pct": v.citation_faithfulness,
        "version_faithfulness_pct": v.version_faithfulness,
    }


def run_evaluation(out_dir: str | Path | None = None, *, llm: TriageLLM | None = None,
                   reranker: Reranker | None = None, index: AdvisoryIndex | None = None,
                   variants: tuple[str, ...] = ("cve-patchrag", "cve-patchrag-aggressive"),
                   benchmark: Path = BENCHMARK, stress: bool = True, write: bool = True) -> dict:
    from common.settings import get_settings
    cfg = get_settings()
    t0 = time.monotonic()
    llm = llm or get_llm(cfg)
    reranker = reranker or get_reranker(cfg)
    index = index or build_snapshot_index()
    repos = benchmark_repos(benchmark)
    alerts = [a for r in repos for a in baseline_alerts(r, index, cfg.target_python)]

    base = score_baseline(alerts)
    results = [base]
    thresholds = {"cve-patchrag": 0.8, "cve-patchrag-aggressive": 0.4}
    default_reports = None
    for name in variants:
        eng = TriageEngine(index, llm, reranker, cfg.target_python,
                           suppress_min_confidence=thresholds[name])
        reports = {r.name: eng.analyze(r) for r in repos}
        results.append(score_system(name, alerts, reports))
        if name == "cve-patchrag":
            default_reports = reports
    if default_reports is not None:
        ro = score_system("cve-patchrag-reachable-only", alerts, default_reports,
                          flag_verdicts=frozenset({Verdict.REACHABLE}))
        results.append(ro)

    rows = [_row(v, base.confusion) for v in results]
    summary = {
        "meta": {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "llm": llm.name, "reranker": reranker.name, "embedder": index.embedder.name,
            "benchmark_repos": len(repos), "alerts": len(alerts),
            "exploitable_alerts": sum(a.label for a in alerts),
            "benchmark_hash": dataset_hash([benchmark, ADVISORY_SNAPSHOT]),
            "python": platform.python_version(), "seconds": None,
            "advisory_snapshot": str(ADVISORY_SNAPSHOT.relative_to(ROOT)),
        },
        "rows": rows,
        "guardrail_stress": guardrail_stress(alerts, index, reranker, repos) if stress else None,
        "per_repo": {r.name: {"alerts": sum(a.repo == r.name for a in alerts),
                              "exploitable": sum(a.label for a in alerts if a.repo == r.name)}
                     for r in repos},
    }
    summary["meta"]["seconds"] = round(time.monotonic() - t0, 1)
    if write:
        summary["output_dir"] = str(write_outputs(summary, results, out_dir or cfg.results_dir))
    return summary


def _md_table(rows: list[dict]) -> str:
    cols = [("system", "System"), ("alerts_flagged", "Flagged"), ("fp", "FP"), ("fn", "FN"),
            ("fp_reduction_pct", "FP reduction %"), ("precision_pct", "Precision %"),
            ("recall_pct", "Recall %"), ("ndcg_at_5", "NDCG@5"),
            ("citation_faithfulness_pct", "Citation faithfulness %"),
            ("version_faithfulness_pct", "Version faithfulness %")]
    fmt = lambda v: "n/a" if v is None else str(v)
    lines = ["| " + " | ".join(h for _, h in cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r[k]) for k, _ in cols) + " |" for r in rows]
    return "\n".join(lines)


def write_outputs(summary: dict, results: list[VariantResult], out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    stamp = summary["meta"]["timestamp"].replace(":", "").replace("+0000", "Z")
    run_dir = out_dir / stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    with (run_dir / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary["rows"][0]))
        w.writeheader()
        w.writerows(summary["rows"])
    with (run_dir / "per_alert.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "repo", "package", "version", "advisory", "exploitable", "label_why",
                    "verdict", "flagged", "outcome", "reason", "evidence"])
        for v in results:
            for d in v.decisions:
                a = d.alert
                outcome = {(True, True): "TP", (True, False): "FP",
                           (False, True): "FN", (False, False): "TN"}[(d.flagged, a.label)]
                w.writerow([v.name, a.repo, a.package, a.version, a.advisory_id, a.label, a.why,
                            d.verdict, d.flagged, outcome, d.reason, d.evidence])

    m, g = summary["meta"], summary["guardrail_stress"]
    md = [f"# CVE-PatchRAG evaluation ({m['timestamp']})", "",
          f"{m['benchmark_repos']} repos · {m['alerts']} version-matched alerts · "
          f"{m['exploitable_alerts']} exploitable · LLM `{m['llm']}` · reranker `{m['reranker']}` · "
          f"benchmark hash `{m['benchmark_hash']}`", "", _md_table(summary["rows"]), ""]
    if g:
        md += ["**Guardrail stress test** (adversarial LLM inventing versions and CVE ids): "
               f"citation faithfulness {g['citation_faithfulness_pre_pct']}% → "
               f"{g['citation_faithfulness_post_pct']}%, version faithfulness "
               f"{g['version_faithfulness_pre_pct']}% → {g['version_faithfulness_post_pct']}% "
               f"({g['violations_caught']} violations caught across {g['patches']} patches).", ""]
    md += ["Definitions: see `eval/metrics.py`. FP reduction is relative to the baseline's false "
           "positives; NDCG@5 averages repos with ≥2 alerts and ≥1 exploitable one; faithfulness "
           "is n/a for the baseline, which produces no remediation text.", ""]
    (run_dir / "summary.md").write_text("\n".join(md))

    latest = out_dir / "latest"
    if latest.exists():
        shutil.rmtree(latest)
    shutil.copytree(run_dir, latest)
    return run_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate CVE-PatchRAG against a plain version scanner.")
    ap.add_argument("--out", help="results directory (default: settings.results_dir)")
    ap.add_argument("--llm", choices=["auto", "gemini", "mock"], default="mock")
    ap.add_argument("--reranker", choices=["auto", "bge", "lexical"], default="lexical")
    ap.add_argument("--no-aggressive", action="store_true")
    ap.add_argument("--no-stress", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    from common.settings import get_settings
    cfg = get_settings()
    variants = ("cve-patchrag",) if args.no_aggressive else ("cve-patchrag", "cve-patchrag-aggressive")
    s = run_evaluation(args.out, llm=get_llm(cfg, args.llm), reranker=get_reranker(cfg, args.reranker),
                       variants=variants, stress=not args.no_stress)
    print(Path(s["output_dir"], "summary.md").read_text())
    print(f"written to {s['output_dir']} (and {Path(s['output_dir']).parent / 'latest'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
