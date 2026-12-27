"""
ingestion/models.py — normalised advisory model shared by loader, dedupe,
symbol extraction, version math and the Qdrant indexer.

One `Advisory` can be a single OSV record (straight from the loader) or a
merged group of aliases (after dedupe). Merging only ever unions data, so the
same type serves both.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Literal

SymbolSource = Literal["osv-imports", "text-qualified", "patch", "text-inferred", "llm"]

# Higher wins when the same symbol comes from several sources.
SOURCE_CONFIDENCE: dict[str, float] = {
    "osv-imports": 1.0,     # maintainer-curated ecosystem_specific.imports
    "text-qualified": 0.8,  # `orjson.loads()` written out with the package's import name
    "patch": 0.7,           # function modified by the fix commit (often internal)
    "text-inferred": 0.5,   # "the full_load method" -> yaml.full_load
    "llm": 0.4,             # Step 4 fallback
}

# Small CWE name table: gives the dense embedding words like "deserialization"
# that advisories often leave implicit.
CWE_NAMES: dict[str, str] = {
    "CWE-20": "Improper Input Validation",
    "CWE-22": "Path Traversal",
    "CWE-78": "OS Command Injection",
    "CWE-79": "Cross-site Scripting (XSS)",
    "CWE-89": "SQL Injection",
    "CWE-94": "Code Injection",
    "CWE-95": "Eval Injection",
    "CWE-113": "HTTP Response Splitting",
    "CWE-200": "Exposure of Sensitive Information",
    "CWE-287": "Improper Authentication",
    "CWE-295": "Improper Certificate Validation",
    "CWE-327": "Broken or Risky Cryptographic Algorithm",
    "CWE-328": "Weak Hash",
    "CWE-347": "Improper Verification of Cryptographic Signature",
    "CWE-352": "Cross-Site Request Forgery (CSRF)",
    "CWE-400": "Uncontrolled Resource Consumption (Denial of Service)",
    "CWE-502": "Deserialization of Untrusted Data",
    "CWE-601": "Open Redirect",
    "CWE-611": "XML External Entity (XXE)",
    "CWE-776": "XML Entity Expansion (Billion Laughs)",
    "CWE-863": "Incorrect Authorization",
    "CWE-918": "Server-Side Request Forgery (SSRF)",
    "CWE-1321": "Prototype Pollution",
    "CWE-1333": "Regular Expression Denial of Service (ReDoS)",
}

_ADVISORY_REPOS = re.compile(r"github\.com/(github|pypa|psf|google|ossf)/"
                             r"(advisory-database|osv|osv\.dev|malicious-packages)/", re.IGNORECASE)
_ID_PRIORITY = (("CVE-", 0), ("GHSA-", 1), ("PYSEC-", 2))
ID_PATTERN = re.compile(r"\b(?:CVE-\d{4}-\d{4,}|GHSA(?:-[23456789cfghjmpqrvwx]{4}){3}|PYSEC-\d{4}-\d+)\b",
                        re.IGNORECASE)


def id_priority(vid: str) -> tuple[int, str]:
    """Display-ID preference: CVE (what humans search for) > GHSA > PYSEC > other."""
    for prefix, rank in _ID_PRIORITY:
        if vid.upper().startswith(prefix):
            return rank, vid
    return 9, vid


@dataclass
class Range:
    type: str                                   # ECOSYSTEM | SEMVER | GIT
    events: list[dict[str, str]]                # [{"introduced": "0"}, {"fixed": "1.2"}]
    repo: str | None = None


@dataclass
class AffectedPackage:
    name: str                                   # PEP 503 canonical
    ecosystem: str
    ranges: list[Range] = field(default_factory=list)
    versions: list[str] = field(default_factory=list)
    imports: list[dict] = field(default_factory=list)   # raw ecosystem_specific.imports

    def fixed_versions(self) -> list[str]:
        out = [e["fixed"] for r in self.ranges if r.type != "GIT"
               for e in r.events if "fixed" in e]
        return sorted(set(out), key=_version_key)


@dataclass
class VulnerableSymbol:
    symbol: str                                 # dotted: "yaml.full_load", "PIL.ImageFont"
    package: str                                # canonical dist
    source: str
    confidence: float
    evidence: str = ""                          # short provenance note, e.g. commit sha

    def key(self) -> tuple[str, str]:
        return self.package, self.symbol


@dataclass
class Advisory:
    id: str
    aliases: set[str] = field(default_factory=set)
    summary: str = ""
    details: str = ""
    published: str | None = None
    modified: str | None = None
    withdrawn: str | None = None
    affected: list[AffectedPackage] = field(default_factory=list)
    references: list[dict[str, str]] = field(default_factory=list)
    cwe_ids: set[str] = field(default_factory=set)
    severity: str | None = None                 # CRITICAL | HIGH | MODERATE | LOW
    cvss_vectors: set[str] = field(default_factory=set)
    cvss_score: float | None = None             # from NVD enrichment when available
    symbols: list[VulnerableSymbol] = field(default_factory=list)
    sources: set[str] = field(default_factory=set)   # record ids merged into this one
    github_reviewed: bool = False

    # ---- identity ------------------------------------------------------------- #

    @property
    def all_ids(self) -> set[str]:
        return {self.id, *self.aliases}

    @property
    def display_id(self) -> str:
        return min(self.all_ids, key=id_priority)

    @property
    def packages(self) -> list[str]:
        return sorted({a.name for a in self.affected})

    def pypi_affected(self) -> list[AffectedPackage]:
        return [a for a in self.affected if a.ecosystem.lower() == "pypi"]

    # ---- derived fields --------------------------------------------------------- #

    def fix_commits(self) -> list[str]:
        """Commit/PR URLs in the affected project. GHSA usually types them WEB,
        not FIX, so URL shape decides; edits to the advisory databases
        themselves (github/advisory-database/pull/4942) are not fixes."""
        out = []
        for r in self.references:
            url = r.get("url", "")
            if _ADVISORY_REPOS.search(url):
                continue
            if r.get("type") == "FIX" or re.search(r"github\.com/[^/]+/[^/]+/(commit|pull)/", url):
                out.append(url)
        return sorted(set(out))

    def fixed_versions(self) -> dict[str, list[str]]:
        out: dict[str, set[str]] = {}
        for a in self.affected:
            out.setdefault(a.name, set()).update(a.fixed_versions())
        return {k: sorted(v, key=_version_key) for k, v in out.items()}

    def best_symbols(self) -> list[VulnerableSymbol]:
        """Deduplicated, highest-confidence-first."""
        best: dict[tuple[str, str], VulnerableSymbol] = {}
        for s in self.symbols:
            cur = best.get(s.key())
            if cur is None or s.confidence > cur.confidence:
                best[s.key()] = s
        return sorted(best.values(), key=lambda s: (-s.confidence, s.symbol))

    def content_hash(self) -> str:
        """Stable fingerprint of everything that goes into Qdrant; the
        checkpoint uses it to re-upsert only advisories that changed."""
        blob = json.dumps(self.to_payload(include_hash=False), sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    # ---- serialisation ------------------------------------------------------------ #

    def to_payload(self, include_hash: bool = True, max_details: int = 4000) -> dict:
        syms = self.best_symbols()
        payload = {
            "id": self.display_id,
            "all_ids": sorted(self.all_ids),
            "summary": self.summary,
            "details": self.details[:max_details],
            "published": self.published,
            "modified": self.modified,
            "packages": self.packages,
            "symbols": [s.symbol for s in syms],
            "symbol_details": [asdict(s) for s in syms],
            "cwe_ids": sorted(self.cwe_ids),
            "severity": self.severity,
            "cvss_vectors": sorted(self.cvss_vectors),
            "cvss_score": self.cvss_score,
            "affected": [
                {"package": a.name, "ecosystem": a.ecosystem,
                 "ranges": [asdict(r) for r in a.ranges if r.type != "GIT"],
                 "versions": a.versions}
                for a in sorted(self.affected, key=lambda a: a.name)
            ],
            "fixed_versions": self.fixed_versions(),
            "fix_commits": self.fix_commits(),
            "references": sorted({r["url"] for r in self.references if r.get("url")})[:25],
            "github_reviewed": self.github_reviewed,
        }
        if include_hash:
            payload["content_hash"] = self.content_hash()
        return payload

    def bm25_text(self) -> str:
        """Lexical document: ids and symbols repeated in split form so BM25's
        tokenizer (which drops punctuation) still matches `yaml.load` and
        `CVE-2020-1747` token by token."""
        syms = [s.symbol for s in self.best_symbols()]
        split = [p for s in syms for p in s.split(".")]
        parts = [*sorted(self.all_ids), *self.packages, *syms, *split,
                 *sorted(self.cwe_ids), *(CWE_NAMES.get(c, "") for c in sorted(self.cwe_ids)),
                 self.summary, self.details[:4000]]
        return " ".join(p for p in parts if p)

    def dense_text(self) -> str:
        cwe = "; ".join(f"{c} {CWE_NAMES.get(c, '')}".strip() for c in sorted(self.cwe_ids))
        head = f"{', '.join(self.packages)}: {self.summary}".strip(": ")
        return "\n".join(p for p in (head, cwe, self.details[:2000]) if p)


def _version_key(v: str):
    from packaging.version import InvalidVersion, Version
    try:
        return (0, Version(v), "")
    except InvalidVersion:
        return (1, None, v)
