"""
ingestion/dedupe.py — collapse PYSEC / GHSA / CVE twins into one advisory.

    PYSEC-2020-96 ──aliases──▶ CVE-2020-1747, GHSA-6757-jp84-gxfx
    GHSA-6757-jp84-gxfx ──aliases──▶ CVE-2020-1747
                          │
                 union-find over ids ∪ aliases
                          ▼
    CVE-2020-1747  {all_ids: CVE, GHSA, PYSEC}  one Qdrant point

Union-find (not pairwise matching) because alias links are only transitively
complete: A lists B, B lists C, A never mentions C.

Merge policy is "union, never pick": ranges, versions, imports, references,
CWEs and CVSS vectors from every twin are kept. Text comes from the most
curated source (reviewed GHSA > PYSEC > unreviewed GHSA). Where twins disagree
on a range boundary (GHSA: introduced 5.1b7, PYSEC: 5.1) both ranges survive
and versions.py ORs them, so the merge can only widen what counts as affected.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Iterable

from ingestion.models import AffectedPackage, Advisory, _version_key

_SEVERITY_RANK = {"LOW": 1, "MODERATE": 2, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:          # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


@dataclass
class DedupeStats:
    input_records: int = 0
    withdrawn: int = 0
    groups: int = 0
    merged_groups: int = 0              # groups built from 2+ records
    dropped_other_ecosystems: int = 0
    largest_group: list[str] = field(default_factory=list)


def _norm_id(x: str) -> str:
    return x.strip().upper()


def _text_rank(a: Advisory) -> tuple:
    """Lower is better: reviewed GHSA, then PYSEC, then the rest."""
    if a.id.upper().startswith("GHSA-") and a.github_reviewed:
        return (0, a.id)
    if a.id.upper().startswith("PYSEC-"):
        return (1, a.id)
    return (2, a.id)


def _merge_affected(items: list[AffectedPackage]) -> list[AffectedPackage]:
    merged: dict[tuple[str, str], AffectedPackage] = {}
    for a in items:
        key = (a.ecosystem.lower(), a.name)
        cur = merged.get(key)
        if cur is None:
            merged[key] = AffectedPackage(a.name, a.ecosystem, list(a.ranges),
                                          list(a.versions), list(a.imports))
            continue
        seen = {json.dumps([r.type, r.events], sort_keys=True) for r in cur.ranges}
        for r in a.ranges:
            k = json.dumps([r.type, r.events], sort_keys=True)
            if k not in seen:
                cur.ranges.append(r)
                seen.add(k)
        cur.versions = sorted(set(cur.versions) | set(a.versions), key=_version_key)
        imp_seen = {json.dumps(i, sort_keys=True) for i in cur.imports}
        cur.imports += [i for i in a.imports if json.dumps(i, sort_keys=True) not in imp_seen]
    return list(merged.values())


def merge_group(group: list[Advisory]) -> Advisory:
    group = sorted(group, key=_text_rank)
    primary = group[0]
    # Case-insensitive identity, but keep the canonical spelling (GHSA bodies are
    # lowercase; uppercasing them would break exact-id lookups downstream).
    by_key: dict[str, str] = {}
    for a in group:
        for i in sorted(a.all_ids, key=lambda x: (x != a.id, x)):
            by_key.setdefault(_norm_id(i), i.strip())
    all_ids = set(by_key.values())
    out = Advisory(id=primary.id)

    out.summary = next((a.summary for a in group if a.summary), "")
    out.details = primary.details or max((a.details for a in group), key=len, default="")
    out.affected = _merge_affected([p for a in group for p in a.affected])
    refs = {}
    for a in group:
        for r in a.references:
            refs.setdefault(r["url"], r)
    out.references = list(refs.values())
    out.cwe_ids = {c for a in group for c in a.cwe_ids}
    out.cvss_vectors = {v for a in group for v in a.cvss_vectors}
    sevs = [a.severity for a in group if a.severity]
    out.severity = max(sevs, key=lambda s: _SEVERITY_RANK.get(s, 0)) if sevs else None
    pubs = [a.published for a in group if a.published]
    mods = [a.modified for a in group if a.modified]
    out.published = min(pubs) if pubs else None
    out.modified = max(mods) if mods else None
    out.github_reviewed = any(a.github_reviewed for a in group)
    out.symbols = [s for a in group for s in a.symbols]
    out.sources = {s for a in group for s in a.sources}

    # Final identity: humans search by CVE, so the display id becomes the point id
    out.aliases = all_ids
    out.id = out.display_id
    out.aliases.discard(out.id)
    return out


def dedupe(advisories: Iterable[Advisory], ecosystem: str | None = "PyPI",
           drop_withdrawn: bool = True) -> tuple[list[Advisory], DedupeStats]:
    stats = DedupeStats()
    kept: list[Advisory] = []
    for a in advisories:
        stats.input_records += 1
        if drop_withdrawn and a.withdrawn:
            stats.withdrawn += 1
            continue
        kept.append(a)

    uf = _UnionFind()
    for a in kept:
        uf.find(_norm_id(a.id))
        for alias in a.aliases:
            uf.union(_norm_id(a.id), _norm_id(alias))

    groups: dict[str, list[Advisory]] = {}
    for a in kept:
        groups.setdefault(uf.find(_norm_id(a.id)), []).append(a)

    out: list[Advisory] = []
    for members in groups.values():
        merged = merge_group(members)
        if ecosystem:
            merged.affected = [p for p in merged.affected
                               if p.ecosystem.lower() == ecosystem.lower()]
            if not merged.affected:
                stats.dropped_other_ecosystems += 1
                continue
        if len(members) > 1:
            stats.merged_groups += 1
        if len(members) > len(stats.largest_group):
            stats.largest_group = sorted(m.id for m in members)
        out.append(merged)

    stats.groups = len(out)
    return sorted(out, key=lambda a: a.id), stats
