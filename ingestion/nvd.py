"""
ingestion/nvd.py — optional NIST NVD enrichment (CVE API 2.0 / JSON 2.0 feeds).

OSV already carries most of what we need. NVD fills three gaps:
  * CVSS base score (OSV has vectors; GHSA has a label; NVD has the number)
  * CWE ids for PYSEC-only records (PyPA rarely sets them)
  * a description when an OSV record has none

Input: API 2.0 responses or yearly feeds (nvdcve-2.0-YYYY.json[.gz]) saved to
disk. Fetching is left to the notebook, since NVD rate limits (5 req/30 s without
an API key) make it a poor fit for an inline pipeline step.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from ingestion.models import Advisory


@dataclass
class NvdRecord:
    cve_id: str
    description: str = ""
    cwe_ids: set[str] = field(default_factory=set)
    cvss_score: float | None = None
    cvss_vector: str | None = None
    severity: str | None = None


_METRIC_ORDER = ("cvssMetricV40", "cvssMetricV31", "cvssMetricV30", "cvssMetricV2")


def parse_nvd_item(cve: dict) -> NvdRecord:
    rec = NvdRecord(cve_id=cve["id"])
    rec.description = next((d["value"] for d in cve.get("descriptions", [])
                            if d.get("lang") == "en"), "")
    for w in cve.get("weaknesses", []):
        for d in w.get("description", []):
            v = d.get("value", "")
            if v.startswith("CWE-"):
                rec.cwe_ids.add(v)
    metrics = cve.get("metrics", {})
    for key in _METRIC_ORDER:
        entries = metrics.get(key) or []
        if not entries:
            continue
        primary = next((e for e in entries if e.get("type") == "Primary"), entries[0])
        data = primary.get("cvssData", {})
        rec.cvss_score = data.get("baseScore")
        rec.cvss_vector = data.get("vectorString")
        rec.severity = (data.get("baseSeverity") or primary.get("baseSeverity") or "").upper() or None
        break
    return rec


def load_nvd(paths: Iterable[str | Path]) -> dict[str, NvdRecord]:
    out: dict[str, NvdRecord] = {}
    for p in paths:
        p = Path(p)
        raw = gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
        data = json.loads(raw)
        for item in data.get("vulnerabilities", []):
            cve = item.get("cve") or {}
            if cve.get("id"):
                out[cve["id"].upper()] = parse_nvd_item(cve)
    return out


def enrich(advisories: Iterable[Advisory], nvd: dict[str, NvdRecord]) -> int:
    """Fill gaps in place; never overwrites curated OSV/GHSA values. Returns the
    number of advisories touched."""
    touched = 0
    for adv in advisories:
        cves = [i for i in adv.all_ids if i.upper().startswith("CVE-")]
        hit = next((nvd[c.upper()] for c in cves if c.upper() in nvd), None)
        if hit is None:
            continue
        touched += 1
        adv.cwe_ids |= hit.cwe_ids
        if adv.cvss_score is None:
            adv.cvss_score = hit.cvss_score
        if hit.cvss_vector:
            adv.cvss_vectors.add(hit.cvss_vector)
        if not adv.severity and hit.severity:
            adv.severity = "MODERATE" if hit.severity == "MEDIUM" else hit.severity
        if not adv.details and hit.description:
            adv.details = hit.description
    return touched
