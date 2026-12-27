"""
agent/triage.py — repo-level orchestration: analyze once, run the graph per
flagged dependency, aggregate a report.

    repo ─▶ call graph (Step 1) ─┐
         ─▶ dependencies (Step 2) ┼─▶ raw alerts (version scan vs Qdrant) ─▶ graph × N ─▶ RepoReport
         ─▶ import links ─────────┘

"Raw alerts" are exactly what a version-only scanner (pip-audit/Dependabot)
reports: advisories whose ranges match the installed version. The gap between
raw alerts and actionable findings is the false-positive reduction that the
evaluation step measures.

    python -m agent.triage tests/fixtures/vuln_app --llm mock --json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from agent.graph import build_graph
from agent.llm import TriageLLM, get_llm
from agent.models import ACTIONABLE, SUPPRESSED, DependencyAlert, Finding, PatchProposal, jsonable
from agent.nodes import TriageContext, version_status
from agent.patcher import unified_diff
from agent.reranker import Reranker, get_reranker
from analyzer.call_graph import CallGraph
from analyzer.dependencies import (DependencyReport, LinkReport, TargetEnv, link_imports,
                                   parse_dependencies)
from ingestion.indexer import AdvisoryIndex

log = logging.getLogger(__name__)


@dataclass
class PackageResult:
    alert: DependencyAlert
    findings: list[Finding]
    patch: PatchProposal | None
    trace: list[str]


@dataclass
class RepoReport:
    repo: str
    llm: str
    reranker: str
    packages: list[PackageResult] = field(default_factory=list)
    combined_diff: str = ""
    seconds: float = 0.0

    @property
    def raw_alerts(self) -> int:
        return sum(len(p.alert.advisory_ids) for p in self.packages)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for p in self.packages:
            for f in p.findings:
                out[f.verdict.value] = out.get(f.verdict.value, 0) + 1
        return dict(sorted(out.items()))

    def summary(self) -> dict:
        findings = [f for p in self.packages for f in p.findings]
        suppressed = sum(f.verdict in SUPPRESSED for f in findings)
        actionable = sum(f.verdict in ACTIONABLE for f in findings)
        patches = [p.patch for p in self.packages if p.patch]
        return {
            "raw_alerts": self.raw_alerts,
            "findings": len(findings),
            "actionable": actionable,
            "suppressed": suppressed,
            # Share of version-matched alerts the verifier suppressed. NOT a false-positive
            # rate: that needs ground-truth labels (see eval/).
            "suppression_rate_pct": round(100 * suppressed / len(findings), 1) if findings else 0.0,
            "verdicts": self.counts(),
            "patches": len([p for p in patches if p.target_version]),
            "guardrail_violations": sum(len(p.guardrail.violations) for p in patches),
            "unfixed_advisories": sorted({u for p in patches for u in p.unfixed}),
        }

    def to_dict(self) -> dict:
        return {"repo": self.repo, "llm": self.llm, "reranker": self.reranker,
                "seconds": self.seconds, "summary": self.summary(),
                "packages": jsonable(self.packages), "combined_diff": self.combined_diff}


def build_alerts(deps: DependencyReport, link: LinkReport, cg: CallGraph, ctx: TriageContext,
                 include_dev: bool = False) -> list[DependencyAlert]:
    ext = sorted(cg.external_symbols(origin="third_party"))
    alerts = []
    for dep in sorted(deps.dependencies.values(), key=lambda d: d.name):
        if not dep.marker_applies:
            continue
        if not include_dev and dep.groups <= {"dev"}:
            continue
        imports = sorted(m for m, r in link.resolutions.items() if r.distribution == dep.name)
        called = [s for s in ext if any(s == m or s.startswith(m + ".") for m in imports)]
        alert = DependencyAlert(
            package=dep.name, display_name=dep.display_name, version=dep.resolved_version,
            specifier=dep.specifier, version_confidence=dep.confidence, groups=sorted(dep.groups),
            import_names=imports, called_symbols=called, manifest_sources=dep.sources)
        alert.advisory_ids = sorted(p["id"] for p in ctx.advisories_for(dep.name)
                                    if version_status(alert, p) != "not_affected")
        if alert.advisory_ids:
            alerts.append(alert)
    return alerts


class TriageEngine:
    def __init__(self, index: AdvisoryIndex, llm: TriageLLM | None = None,
                 reranker: Reranker | None = None, target_python: str = "3.11",
                 suppress_min_confidence: float = 0.8) -> None:
        self.index = index
        self.llm = llm or get_llm()
        self.reranker = reranker or get_reranker()
        self.target_python = target_python
        self.suppress_min_confidence = suppress_min_confidence

    def analyze(self, repo: str | Path, entries: list[str] | None = None,
                include_dev: bool = False) -> RepoReport:
        t0 = time.monotonic()
        repo = Path(repo).resolve()
        cg = CallGraph.build(repo)
        deps = parse_dependencies(repo, TargetEnv(python_version=self.target_python))
        link = link_imports(deps, cg.third_party_imports)
        ctx = TriageContext(repo=repo, index=self.index, llm=self.llm, reranker=self.reranker,
                            call_graph=cg, deps=deps, link=link, entries=entries,
                            suppress_min_confidence=self.suppress_min_confidence)
        graph = build_graph(ctx)
        report = RepoReport(str(repo), self.llm.name, self.reranker.name)
        for alert in build_alerts(deps, link, cg, ctx, include_dev):
            state = graph.invoke({"alert": alert, "trace": []})
            report.packages.append(PackageResult(alert, state.get("findings", []),
                                                 state.get("patch"), state.get("trace", [])))
        report.combined_diff = unified_diff(ctx.original_files, ctx.working_files)
        report.seconds = round(time.monotonic() - t0, 2)
        return report


def render_text(r: RepoReport) -> str:
    s = r.summary()
    lines = [f"CVE-PatchRAG triage: {r.repo}  (llm={r.llm}, reranker={r.reranker}, {r.seconds}s)",
             f"raw version-matched alerts: {s['raw_alerts']}  →  actionable: {s['actionable']}, "
             f"suppressed: {s['suppressed']} ({s['suppression_rate_pct']}% of alerts)", ""]
    for p in r.packages:
        a = p.alert
        lines.append(f"■ {a.display_name} {a.version or a.specifier}  "
                     f"[{p.patch.priority if p.patch else '-'}]")
        for f in p.findings:
            lines.append(f"   {f.verdict.value:22} {f.advisory_id:16} {f.summary[:70]}")
            lines.append(f"   {'':22} └ {f.reason}")
            for chk in f.symbol_checks:
                for hop in chk.path:
                    lines.append(f"   {'':24}{hop}")
                if chk.path:
                    break
        if p.patch:
            g = p.patch.guardrail
            lines.append(f"   → upgrade to {p.patch.target_version or 'N/A'} "
                         f"(guardrail {'ok' if g.passed else 'overrode LLM: ' + '; '.join(g.violations)})")
            lines.append(f"     {p.patch.rationale}")
        lines.append("")
    if r.combined_diff:
        lines += ["Combined patch:", r.combined_diff]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from common.settings import get_settings
    from ingestion.embedder import FastEmbedEmbedder, HashingEmbedder

    ap = argparse.ArgumentParser(description="Reachability-aware CVE triage for a Python repo.")
    ap.add_argument("repo")
    ap.add_argument("--llm", choices=["auto", "gemini", "mock"])
    ap.add_argument("--reranker", choices=["auto", "bge", "lexical"])
    ap.add_argument("--embedder", choices=["fastembed", "hashing"], default="fastembed",
                    help="must match the embedder used at ingestion")
    ap.add_argument("-e", "--entry", action="append")
    ap.add_argument("--include-dev", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    cfg = get_settings()
    emb = HashingEmbedder() if args.embedder == "hashing" else FastEmbedEmbedder(cache_dir=str(cfg.model_cache))
    engine = TriageEngine(AdvisoryIndex.from_settings(cfg, emb), get_llm(cfg, args.llm),
                          get_reranker(cfg, args.reranker), cfg.target_python)
    report = engine.analyze(args.repo, args.entry, args.include_dev)
    print(json.dumps(report.to_dict(), indent=2) if args.json else render_text(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
