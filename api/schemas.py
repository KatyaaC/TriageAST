"""api/schemas.py — request/response models (these drive the OpenAPI docs at /docs)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class TriageRequest(BaseModel):
    repo: str = Field(description="Local path under an allowed root, or an https Git URL",
                      examples=["tests/fixtures/vuln_app", "https://github.com/we45/Vulnerable-Flask-App"])
    ref: str | None = Field(None, description="Branch or tag to clone (Git URLs only)")
    entries: list[str] | None = Field(None, description="Entry-point overrides, e.g. app.main:create_app")
    include_dev: bool = False


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    k: int = Field(5, ge=1, le=50)
    packages: list[str] | None = None


class SymbolEvidence(BaseModel):
    symbol: str
    source: str
    confidence: float
    match: str
    matched_sinks: list[str]
    reachable: bool
    call_path: list[str]


class FindingOut(BaseModel):
    advisory_id: str
    all_ids: list[str]
    verdict: str
    reason: str
    summary: str
    severity: str | None
    cwe_ids: list[str]
    version_status: str
    relevance: float
    fixed_versions: list[str]
    references: list[str]
    evidence: list[SymbolEvidence]


class GuardrailOut(BaseModel):
    passed: bool
    violations: list[str]
    rationale_source: str
    llm_version: str | None
    llm_version_accepted: bool


class PatchOut(BaseModel):
    current_version: str | None
    target_version: str | None
    allowed_versions: list[str]
    priority: str
    fixes: list[str]
    unfixed: list[str]
    diff: str
    files_changed: list[str]
    rationale: str
    citations: list[str]
    guardrail: GuardrailOut
    notes: list[str]


class PackageOut(BaseModel):
    package: str
    display_name: str
    version: str | None
    specifier: str
    version_confidence: str
    import_names: list[str]
    called_symbols: list[str]
    advisory_ids: list[str]
    findings: list[FindingOut]
    patch: PatchOut | None
    trace: list[str]


class Summary(BaseModel):
    raw_alerts: int
    findings: int
    actionable: int
    suppressed: int
    suppression_rate_pct: float
    verdicts: dict[str, int]
    patches: int
    guardrail_violations: int
    unfixed_advisories: list[str]


class TriageResponse(BaseModel):
    repo: str
    source: Literal["path", "git"]
    commit: str | None
    llm: str
    reranker: str
    seconds: float
    summary: Summary
    packages: list[PackageOut]
    combined_diff: str


class SearchHit(BaseModel):
    id: str
    score: float
    match: str
    packages: list[str]
    summary: str
    symbols: list[str]


class Health(BaseModel):
    status: Literal["ok", "empty-index"]
    qdrant_mode: str
    collection: str
    points: int
    llm: str
    reranker: str
    embedder: str
