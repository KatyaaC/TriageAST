"""
agent/nodes.py — the four LangGraph nodes. Each is a pure function of
(state, ctx) that returns a partial state update; `ctx` carries the shared,
read-only analysis (call graph, dependency report, Qdrant index, LLM, reranker)
built once per repo by triage.py.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from agent.guardrail import (GuardrailContext, affected_entries, allowed_targets,
                             check_remediation, metadata_versions)
from agent.llm import TriageLLM
from agent.models import (PRIORITY, Candidate, DependencyAlert, Finding, PatchProposal,
                          RewrittenQuery, SymbolCheck, TriageState, Verdict)
from agent.patcher import plan_upgrade, unified_diff
from agent.reranker import Reranker, advisory_text
from analyzer.call_graph import CallGraph
from analyzer.dependencies import DependencyReport, LinkReport, imports_for_distribution
from ingestion.indexer import AdvisoryIndex, canonical_id
from ingestion.versions import is_affected, possibly_affected

log = logging.getLogger(__name__)

CORROBORATED = 0.8      # text-inferred symbol independently confirmed by the LLM


@dataclass
class TriageContext:
    repo: Path
    index: AdvisoryIndex
    llm: TriageLLM
    reranker: Reranker
    call_graph: CallGraph
    deps: DependencyReport
    link: LinkReport
    entries: list[str] | None = None
    suppress_min_confidence: float = 0.8   # only osv-imports / text-qualified symbols may suppress
    hybrid_k: int = 10
    rerank_limit: int = 100
    working_files: dict[str, str] = field(default_factory=dict)   # cumulative manifest edits
    original_files: dict[str, str] = field(default_factory=dict)
    _pkg_cache: dict[str, list[dict]] = field(default_factory=dict)

    def advisories_for(self, package: str) -> list[dict]:
        if package not in self._pkg_cache:
            self._pkg_cache[package] = self.index.by_package(package)
        return self._pkg_cache[package]


def version_status(alert: DependencyAlert, payload: dict) -> str:
    entries = affected_entries(payload, alert.package)
    if not entries:
        return "unknown"
    if alert.version:
        return "affected" if is_affected(alert.version, entries) else "not_affected"
    verdict = possibly_affected(alert.specifier, entries)
    return {True: "possibly_affected", False: "not_affected"}.get(verdict, "unknown")


# --------------------------------------------------------------------------- #
# Node 1: query rewriter
# --------------------------------------------------------------------------- #

def rewrite_node(state: TriageState, ctx: TriageContext) -> dict:
    alert = state["alert"]
    out = ctx.llm.rewrite(alert)
    queries = [RewrittenQuery(q, out.cwe_ids, out.symbols) for q in out.queries]
    return {"queries": queries,
            "trace": [f"rewrite[{ctx.llm.name}]: {len(queries)} queries, cwes={out.cwe_ids}"]}


# --------------------------------------------------------------------------- #
# Node 2: hybrid retriever + reranker
# --------------------------------------------------------------------------- #

def retrieve_node(state: TriageState, ctx: TriageContext) -> dict:
    alert, queries = state["alert"], state.get("queries", [])
    cands: dict[str, Candidate] = {}

    # (a) exhaustive package scan: recall for version matching can't depend on top-k
    for p in ctx.advisories_for(alert.package):
        cands[p["id"]] = Candidate(p["id"], p, ["package-scan"])

    # (b) hybrid BM25 + dense (+ exact symbol) search: relevance signal
    symbols = sorted({*alert.called_symbols, *(s for q in queries for s in q.symbols)})
    for q in queries:
        text = " ".join([q.text, *q.cwe_ids])
        for h in ctx.index.search(text, k=ctx.hybrid_k, packages=[alert.package], symbols=symbols):
            c = cands.setdefault(h.id, Candidate(h.id, h.payload, []))
            if h.match not in c.retrieved_by:
                c.retrieved_by.append(h.match)

    # (c) version gate
    kept, dropped = [], 0
    for c in cands.values():
        c.version_status = version_status(alert, c.payload)
        if c.version_status == "not_affected":
            dropped += 1
        else:
            kept.append(c)

    # (d) rerank against how the repo actually uses the package
    rq = " ".join(q.text for q in queries) + " uses: " + " ".join(alert.called_symbols[:20])
    head = kept[: ctx.rerank_limit]
    for c, s in zip(head, ctx.reranker.scores(rq, [advisory_text(c.payload) for c in head])):
        c.relevance = s
    kept.sort(key=lambda c: ("exact-symbol" not in c.retrieved_by, -c.relevance, c.id))
    return {"candidates": kept,
            "trace": [f"retrieve: {len(cands)} candidates, {dropped} version-excluded, "
                      f"{len(kept)} kept, reranked by {ctx.reranker.name}"]}


# --------------------------------------------------------------------------- #
# Node 3: symbol + reachability verifier
# --------------------------------------------------------------------------- #

def _import_roots(alert: DependencyAlert) -> set[str]:
    return set(alert.import_names) | imports_for_distribution(alert.package)


def check_symbol(cg: CallGraph, symbol: str, source: str, confidence: float,
                 entries: list[str] | None) -> SymbolCheck:
    chk = SymbolCheck(symbol, source, confidence)
    sinks = [s for s in cg.sinks_for(symbol)]
    if sinks:
        chk.match = "exact" if any(s == f"ext:{symbol}" for s in sinks) else "prefix"
        targets = [symbol]
    else:
        # Re-exports: advisory says jwt.api_jwt.PyJWT.decode, code calls jwt.decode
        top, last = symbol.split(".")[0], symbol.rsplit(".", 1)[-1]
        tails = sorted(s for s in cg.external_symbols(origin=None)
                       if s.split(".")[0] == top and s.rsplit(".", 1)[-1] == last and "." in symbol)
        if not tails:
            return chk
        chk.match, sinks, targets = "tail", [f"ext:{t}" for t in tails], tails
    chk.matched_sinks = [s.removeprefix("ext:") for s in sinks]
    chk.present = True
    for t in targets:
        r = cg.reachability(t, entries)
        if r.reachable:
            best = r.paths[0]
            chk.reachable, chk.path_confidence = True, best.confidence
            chk.path = best.render().splitlines()
            break
    return chk


def verify_node(state: TriageState, ctx: TriageContext) -> dict:
    alert, cg = state["alert"], ctx.call_graph
    roots = _import_roots(alert)
    findings: list[Finding] = []
    llm_used = 0
    for c in state.get("candidates", []):
        p = c.payload
        syms = [(d["symbol"], d["source"], d["confidence"]) for d in p.get("symbol_details", [])
                if d["symbol"].split(".")[0] in roots]
        if not syms:
            extracted = ctx.llm.extract_symbols(p, sorted(roots))
            llm_used += 1
            syms = [(s, "llm", 0.4) for s in extracted]
        elif max(conf for _, _, conf in syms) < ctx.suppress_min_confidence:
            # Only weak (inferred/patch) symbols: ask the LLM independently. Where it
            # names the SAME symbol, two independent signals agree -> strong evidence.
            extracted = set(ctx.llm.extract_symbols(p, sorted(roots)))
            llm_used += 1
            known = {s for s, _, _ in syms}
            syms = [(s, f"{src}+llm", max(conf, CORROBORATED)) if s in extracted else (s, src, conf)
                    for s, src, conf in syms]
            syms += [(s, "llm", 0.4) for s in sorted(extracted - known)]
        checks = [check_symbol(cg, s, src, conf, ctx.entries) for s, src, conf in syms]
        verdict, reason = _decide(alert, checks, cg, ctx)
        findings.append(Finding(
            advisory_id=c.id, all_ids=p.get("all_ids", [c.id]), package=alert.package,
            summary=p.get("summary") or p.get("details", "")[:200], severity=p.get("severity"),
            cwe_ids=p.get("cwe_ids", []), version_status=c.version_status, verdict=verdict,
            reason=reason, symbol_checks=checks, relevance=c.relevance,
            fixed_versions=p.get("fixed_versions", {}).get(alert.package, []),
            references=p.get("references", [])[:8]))
    findings.sort(key=lambda f: (PRIORITY[f.verdict], -f.relevance, f.advisory_id))
    counts = {}
    for f in findings:
        counts[f.verdict.value] = counts.get(f.verdict.value, 0) + 1
    return {"findings": findings,
            "trace": [f"verify: {counts} (llm symbol extraction on {llm_used})"]}


def _decide(alert: DependencyAlert, checks: list[SymbolCheck], cg: CallGraph,
            ctx: TriageContext) -> tuple[Verdict, str]:
    hit = next((c for c in checks if c.reachable), None)
    if hit:
        q = "" if hit.path_confidence == "high" else " (path uses heuristic edges)"
        return Verdict.REACHABLE, f"{hit.symbol} is reachable from an entry point{q}"
    called = next((c for c in checks if c.present), None)
    if called:
        return (Verdict.PRESENT_UNREACHABLE,
                f"{called.symbol} is called ({', '.join(called.matched_sinks[:3])}) "
                "but no entry point reaches it")
    strong = [c for c in checks if c.confidence >= ctx.suppress_min_confidence]
    if strong and alert.import_names:
        return (Verdict.NOT_CALLED,
                f"vulnerable API ({', '.join(c.symbol for c in strong[:3])}, source "
                f"{strong[0].source}) is never called; the repo uses other {alert.display_name} APIs")
    if not alert.import_names:
        return (Verdict.NEEDS_REVIEW,
                f"{alert.display_name} is not imported directly; another dependency may call the "
                "vulnerable code")
    # Package-level fallback: symbols unknown or too uncertain to suppress on
    reachable = present = False
    for root in sorted(set(alert.import_names)):
        r = cg.reachability(root, ctx.entries)
        reachable |= r.reachable
        present |= r.present
    weak = f" (symbols {', '.join(c.symbol for c in checks[:2])} not matched)" if checks else ""
    if reachable:
        return (Verdict.POTENTIALLY_REACHABLE,
                f"vulnerable symbol unknown{weak}; {alert.display_name} code is reachable")
    if present:
        return (Verdict.PRESENT_UNREACHABLE,
                f"{alert.display_name} is only called from code no entry point reaches{weak}")
    return (Verdict.NEEDS_REVIEW,
            f"{alert.display_name} is imported but no calls into it were resolved{weak}")


# --------------------------------------------------------------------------- #
# Node 4: cited patch generator + guardrail
# --------------------------------------------------------------------------- #

def _major(v: str) -> int | None:
    try:
        from packaging.version import Version
        return Version(v).major
    except Exception:
        return None


def has_affected_findings(state: TriageState) -> str:
    return "patch" if state.get("findings") else "end"


def patch_node(state: TriageState, ctx: TriageContext) -> dict:
    alert, findings = state["alert"], state.get("findings", [])
    payloads = [c.payload for c in state.get("candidates", [])
                if c.id in {f.advisory_id for f in findings}]
    plan = allowed_targets(alert.version, payloads, alert.package)

    top = [{"advisory_id": f.advisory_id, "verdict": f.verdict.value, "summary": f.summary[:240],
            "severity": f.severity, "fixed_versions": f.fixed_versions, "reason": f.reason}
           for f in findings[:8]]
    rem = ctx.llm.remediate(alert.display_name, alert.version, top, plan.allowed)

    retrieved = {canonical_id(i) for c in state.get("candidates", [])
                 for i in c.payload.get("all_ids", [c.id])}
    gctx = GuardrailContext(alert.display_name, alert.version, plan.allowed, retrieved,
                            metadata_versions(payloads, alert.package),
                            {str(p.get("cvss_score")) for p in payloads if p.get("cvss_score")})
    target, rationale, citations, report = check_remediation(rem, gctx, top)

    diff, changed, notes = "", [], []
    if target:
        dep = ctx.deps.get(alert.package)
        before = {}
        res = plan_upgrade(ctx.repo, ctx.working_files, dep, alert.package, alert.display_name,
                           target, plan.fixable, ctx.deps.lockfiles)
        for rel in res.files:
            if rel not in ctx.original_files:
                p = ctx.repo / rel
                ctx.original_files[rel] = p.read_text() if p.is_file() else ""
            before[rel] = ctx.working_files.get(rel, ctx.original_files[rel])
        diff = unified_diff(before, res.files)
        ctx.working_files.update(res.files)
        changed, notes = sorted(res.files), res.notes
    else:
        notes = ["no released version fixes every affected advisory; see rationale for mitigation"]
    if plan.unfixed:
        notes.append(f"no fix released yet for: {', '.join(plan.unfixed)}")
    if target and alert.version and _major(target) != _major(alert.version):
        notes.append(f"major-version upgrade ({alert.version} → {target}): review the changelog "
                     "for breaking changes before merging")

    verdicts = {f.verdict for f in findings}
    priority = ("urgent" if Verdict.REACHABLE in verdicts else
                "review" if verdicts & {Verdict.POTENTIALLY_REACHABLE, Verdict.NEEDS_REVIEW} else
                "routine")
    proposal = PatchProposal(
        package=alert.display_name, current_version=alert.version, target_version=target,
        allowed_versions=plan.allowed, fixes=plan.fixable, unfixed=plan.unfixed,
        priority=priority, diff=diff, files_changed=changed, rationale=rationale,
        citations=citations, guardrail=report, notes=notes)
    status = "passed" if report.passed else f"{len(report.violations)} violation(s)"
    return {"patch": proposal,
            "trace": [f"patch: target={target} allowed={plan.allowed[:4]} guardrail {status}"]}
