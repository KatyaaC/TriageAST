"""
agent/guardrail.py — nothing the LLM says about versions or sources ships
unless the retrieved advisory metadata backs it.

  allowed_targets()   the only versions a patch may pin: fixed versions taken
                      from the advisories themselves, >= installed, and not
                      affected by ANY merged range of ANY advisory being fixed
                      (catches "the 1.5 fix is itself hit by a regression")
  check_remediation() validates the LLM's target_version, citations and every
                      version number in its rationale; any violation swaps in
                      the minimal safe version and a deterministic rationale
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from packaging.version import InvalidVersion, Version

from agent.llm import MockLLM, RemediationOut
from agent.models import GuardrailReport
from ingestion.indexer import canonical_id
from ingestion.models import ID_PATTERN, AffectedPackage, Range
from ingestion.versions import is_affected

_VERSION_TOKEN = re.compile(r"(?<![\w.-])v?(\d+(?:\.\d+)+(?:(?:a|b|rc|\.post|\.dev)\d+)?)(?![\w.]*\d)")


def affected_entries(payload: dict, package: str) -> list[AffectedPackage]:
    return [AffectedPackage(a["package"], a.get("ecosystem", "PyPI"),
                            [Range(r["type"], r["events"], r.get("repo")) for r in a.get("ranges", [])],
                            list(a.get("versions", [])))
            for a in payload.get("affected", []) if a.get("package") == package]


def _v(s: str | None) -> Version | None:
    try:
        return Version(s) if s else None
    except InvalidVersion:
        return None


@dataclass
class TargetPlan:
    allowed: list[str]
    fixable: list[str]           # advisory ids that have at least one fixed release
    unfixed: list[str]           # advisory ids with no fixed release at all


def allowed_targets(current: str | None, payloads: list[dict], package: str) -> TargetPlan:
    per_adv = [(p["id"], affected_entries(p, package)) for p in payloads]
    fixable = [(i, e) for i, e in per_adv if any(a.fixed_versions() for a in e)]
    unfixed = [i for i, e in per_adv if not any(a.fixed_versions() for a in e)]
    cands = {f for _, e in fixable for a in e for f in a.fixed_versions()}
    cur = _v(current)
    ok = []
    for c in cands:
        cv = _v(c)
        if cv is None or (cur is not None and cv < cur):
            continue
        if not any(is_affected(c, e) for _, e in fixable):
            ok.append(cv)
    return TargetPlan([str(v) for v in sorted(ok)], [i for i, _ in fixable], unfixed)


@dataclass
class GuardrailContext:
    package: str
    current: str | None
    allowed: list[str]
    retrieved_ids: set[str]                  # canonical ids of every retrieved candidate
    metadata_versions: set[str] = field(default_factory=set)
    cvss_scores: set[str] = field(default_factory=set)


def metadata_versions(payloads: list[dict], package: str) -> set[str]:
    out: set[str] = set()
    for p in payloads:
        for a in affected_entries(p, package):
            out.update(a.versions)
            for r in a.ranges:
                for ev in r.events:
                    out.update(str(v) for v in ev.values())
    return out


def _same_version(a: str, b: str) -> bool:
    va, vb = _v(a), _v(b)
    return va is not None and va == vb


def check_remediation(rem: RemediationOut, ctx: GuardrailContext, findings: list[dict]
                      ) -> tuple[str | None, str, list[str], GuardrailReport]:
    violations: list[str] = []

    # 1. target version must come from advisory metadata
    llm_v = (rem.target_version or "").strip().lstrip("v") or None
    accepted = False
    if ctx.allowed:
        match = next((a for a in ctx.allowed if llm_v and _same_version(a, llm_v)), None)
        if match:
            accepted, target = True, match
        else:
            violations.append(f"target_version {llm_v!r} not in allowed {ctx.allowed}")
            target = ctx.allowed[0]
    else:
        target = None
        if llm_v:
            violations.append(f"target_version {llm_v!r} proposed but no fixed release exists")
        else:
            accepted = True

    # 2. citations must be retrieved advisories
    cited = {canonical_id(c) for c in rem.citations} | {canonical_id(m)
                                                       for m in ID_PATTERN.findall(rem.rationale)}
    bad = sorted(c for c in cited if c not in ctx.retrieved_ids)
    if bad:
        violations.append(f"cites advisories that were not retrieved: {bad}")
    if findings and not cited:
        violations.append("rationale cites no advisory")

    # 3. every version number in the prose must be grounded
    text = ID_PATTERN.sub(" ", rem.rationale)
    grounded = set(ctx.allowed) | ctx.metadata_versions | ctx.cvss_scores | (
        {ctx.current} if ctx.current else set())
    for m in _VERSION_TOKEN.finditer(text):
        tok = m.group(1)
        if re.search(r"python\s*(version\s*)?[<>=~^ ]*$", text[max(0, m.start() - 20):m.start()],
                     re.IGNORECASE):
            continue                     # "Python 3.8+" is an interpreter version, not a package one
        if not any(_same_version(tok, g) or tok == g for g in grounded):
            violations.append(f"rationale mentions ungrounded version {tok!r}")

    if violations:
        fallback = MockLLM().remediate(ctx.package, ctx.current, findings,
                                       [target] + [a for a in ctx.allowed if a != target]
                                       if target else [])
        rationale, citations, source = fallback.rationale, fallback.citations, "template"
    else:
        rationale, source = rem.rationale, "llm"
        citations = sorted(cited)
    report = GuardrailReport(passed=not violations, violations=violations, llm_version=llm_v,
                             llm_version_accepted=accepted, rationale_source=source,
                             llm_citations=sorted(cited))
    return target, rationale, citations, report
