"""
agent/models.py — the triage agent's state and outputs.

One graph run handles one DependencyAlert (one package that a naive version
scanner would flag). The repo-level engine fans out over alerts.

    DependencyAlert ─▶ rewrite ─▶ retrieve ─▶ verify ─▶ (affected?) ─▶ patch
                         │           │           │                       │
                   RewrittenQuery  Candidate   Finding              PatchProposal
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, TypedDict


class Verdict(str, Enum):
    REACHABLE = "reachable"                    # vulnerable symbol reachable from an entry point
    POTENTIALLY_REACHABLE = "potentially_reachable"   # no usable symbol; package code is reachable
    NEEDS_REVIEW = "needs_review"              # transitive / indirect use we cannot see
    PRESENT_UNREACHABLE = "present_unreachable"  # called, but only from dead code
    NOT_CALLED = "not_called"                  # high-confidence symbols, none called
    NOT_AFFECTED = "not_affected"              # installed version outside affected ranges


ACTIONABLE = frozenset({Verdict.REACHABLE, Verdict.POTENTIALLY_REACHABLE, Verdict.NEEDS_REVIEW})
SUPPRESSED = frozenset({Verdict.PRESENT_UNREACHABLE, Verdict.NOT_CALLED})
PRIORITY = {Verdict.REACHABLE: 0, Verdict.POTENTIALLY_REACHABLE: 1, Verdict.NEEDS_REVIEW: 2,
            Verdict.PRESENT_UNREACHABLE: 3, Verdict.NOT_CALLED: 4, Verdict.NOT_AFFECTED: 5}


@dataclass
class DependencyAlert:
    """What a plain dependency scanner (pip-audit style) would report for one package."""
    package: str                         # canonical dist name
    display_name: str
    version: str | None                  # resolved (locked/pinned) version, if known
    specifier: str
    version_confidence: str              # locked | pinned | range | unknown
    groups: list[str]
    import_names: list[str]              # modules in the repo that map to this dist
    called_symbols: list[str]            # ext calls under those modules (call graph)
    manifest_sources: list[str]
    advisory_ids: list[str] = field(default_factory=list)   # version-matched (raw alerts)


@dataclass
class RewrittenQuery:
    text: str
    cwe_ids: list[str] = field(default_factory=list)
    symbols: list[str] = field(default_factory=list)


@dataclass
class Candidate:
    id: str
    payload: dict = field(repr=False)
    retrieved_by: list[str] = field(default_factory=list)   # package-scan | hybrid | exact-symbol | exact-id
    version_status: str = "unknown"      # affected | possibly_affected | not_affected | unknown
    relevance: float = 0.0               # reranker score


@dataclass
class SymbolCheck:
    symbol: str
    source: str
    confidence: float
    match: str = "none"                  # exact | prefix | tail | none
    matched_sinks: list[str] = field(default_factory=list)
    reachable: bool = False
    present: bool = False
    path: list[str] = field(default_factory=list)          # rendered hops
    path_confidence: str | None = None


@dataclass
class Finding:
    advisory_id: str
    all_ids: list[str]
    package: str
    summary: str
    severity: str | None
    cwe_ids: list[str]
    version_status: str
    verdict: Verdict
    reason: str
    symbol_checks: list[SymbolCheck] = field(default_factory=list)
    relevance: float = 0.0
    fixed_versions: list[str] = field(default_factory=list)
    references: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["verdict"] = self.verdict.value
        return d


@dataclass
class GuardrailReport:
    passed: bool
    violations: list[str] = field(default_factory=list)
    llm_version: str | None = None
    llm_version_accepted: bool = False
    rationale_source: str = "llm"        # llm | template
    llm_citations: list[str] = field(default_factory=list)   # what the model cited, pre-guardrail


@dataclass
class PatchProposal:
    package: str
    current_version: str | None
    target_version: str | None
    allowed_versions: list[str]
    fixes: list[str]                     # advisory ids the target resolves
    unfixed: list[str]                   # affected advisories with no fixed release
    priority: str                        # urgent | routine | none
    diff: str
    files_changed: list[str]
    rationale: str
    citations: list[str]
    guardrail: GuardrailReport
    notes: list[str] = field(default_factory=list)


class TriageState(TypedDict, total=False):
    alert: DependencyAlert
    queries: list[RewrittenQuery]
    candidates: list[Candidate]
    findings: list[Finding]
    patch: PatchProposal | None
    trace: list[str]


def jsonable(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if hasattr(obj, "__dataclass_fields__"):
        return {k: jsonable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [jsonable(v) for v in obj]
    return obj
