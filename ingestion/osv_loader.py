"""
ingestion/osv_loader.py — read OSV records from any of the places they live.

  OSV bulk export     https://osv-vulnerabilities.storage.googleapis.com/PyPI/all.zip
                      (JSON; includes PYSEC-* and GHSA-* for PyPI)
  pypa/advisory-database   vulns/<pkg>/PYSEC-*.yaml
  github/advisory-database advisories/**/GHSA-*.json   (all ecosystems)

Every source is streamed record by record, so the 20k-record PyPI zip never
has to sit in memory as one parsed blob.
"""

from __future__ import annotations

import io
import json
import logging
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

from packaging.utils import canonicalize_name

from ingestion.models import AffectedPackage, Advisory, Range

log = logging.getLogger(__name__)

OSV_PYPI_ZIP_URL = "https://osv-vulnerabilities.storage.googleapis.com/PyPI/all.zip"


@dataclass
class LoadStats:
    records: int = 0
    errors: list[str] = field(default_factory=list)


def _load_yaml(text: str) -> dict:
    import yaml  # PyYAML; only needed for pypa/advisory-database checkouts
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    return yaml.load(text, Loader=loader)  # noqa: S506 - SafeLoader / CSafeLoader only


def _decode(name: str, raw: bytes) -> dict:
    text = raw.decode("utf-8", "replace")
    if name.endswith((".yaml", ".yml")):
        return _load_yaml(text)
    return json.loads(text)


def iter_raw_records(source: str | Path, stats: LoadStats | None = None
                     ) -> Iterator[tuple[str, dict]]:
    """Yield (origin, record_dict) from a zip, a directory tree, or a single file."""
    stats = stats or LoadStats()
    path = Path(source)
    if path.is_file() and path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            for name in sorted(zf.namelist()):
                if not name.endswith((".json", ".yaml", ".yml")):
                    continue
                yield from _safe_decode(f"{path.name}:{name}", name, lambda n=name: zf.read(n), stats)
    elif path.is_dir():
        for f in sorted(path.rglob("*")):
            if f.is_file() and f.suffix in (".json", ".yaml", ".yml"):
                yield from _safe_decode(str(f), f.name, f.read_bytes, stats)
    elif path.is_file():
        yield from _safe_decode(str(path), path.name, path.read_bytes, stats)
    else:
        raise FileNotFoundError(path)


def _safe_decode(origin: str, name: str, read, stats: LoadStats) -> Iterator[tuple[str, dict]]:
    try:
        data = _decode(name, read())
    except Exception as e:  # one bad file must not abort a 20k-record load
        stats.errors.append(f"{origin}: {e}")
        return
    if isinstance(data, dict) and data.get("id"):
        stats.records += 1
        yield origin, data


def parse_osv(rec: dict) -> Advisory:
    """Normalise one OSV record (schema 1.x)."""
    db = rec.get("database_specific") or {}
    adv = Advisory(
        id=rec["id"],
        aliases={a for a in rec.get("aliases") or [] if a and a != rec["id"]},
        summary=(rec.get("summary") or "").strip(),
        details=(rec.get("details") or "").strip(),
        published=_s(rec.get("published")),
        modified=_s(rec.get("modified")),
        withdrawn=_s(rec.get("withdrawn")),
        references=[{"type": r.get("type", "WEB"), "url": r["url"]}
                    for r in rec.get("references") or [] if r.get("url")],
        cwe_ids=set(db.get("cwe_ids") or []),
        severity=(db.get("severity") or None),
        cvss_vectors={s["score"] for s in rec.get("severity") or []
                      if isinstance(s, dict) and s.get("score")},
        github_reviewed=bool(db.get("github_reviewed")),
        sources={rec["id"]},
    )
    if isinstance(adv.severity, str):
        adv.severity = adv.severity.upper()
    for aff in rec.get("affected") or []:
        pkg = aff.get("package") or {}
        if not pkg.get("name"):
            continue
        eco_spec = aff.get("ecosystem_specific") or {}
        adv.affected.append(AffectedPackage(
            name=canonicalize_name(pkg["name"]),
            ecosystem=pkg.get("ecosystem", ""),
            ranges=[Range(type=r.get("type", "ECOSYSTEM"),
                          events=[{k: str(v) for k, v in e.items()} for e in r.get("events") or []],
                          repo=r.get("repo"))
                    for r in aff.get("ranges") or []],
            versions=[str(v) for v in aff.get("versions") or []],
            imports=list(eco_spec.get("imports") or []),
        ))
    return adv


def _s(v) -> str | None:
    return None if v is None else str(v)


def load_advisories(sources: Iterable[str | Path], stats: LoadStats | None = None
                    ) -> Iterator[Advisory]:
    stats = stats or LoadStats()
    for src in sources:
        for origin, rec in iter_raw_records(src, stats):
            try:
                yield parse_osv(rec)
            except Exception as e:
                stats.errors.append(f"{origin}: parse error {e}")


def download_osv_zip(dest_dir: str | Path, url: str = OSV_PYPI_ZIP_URL,
                     timeout: float = 120.0) -> Path:
    """Stream the OSV PyPI export to disk (Colab-friendly; ~30 MB). Skips the
    download when a file of the same size is already present."""
    import httpx

    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = dest_dir / "PyPI-all.zip"
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        head = client.head(url)
        size = int(head.headers.get("content-length", 0) or 0)
        if out.exists() and size and out.stat().st_size == size:
            log.info("OSV dump already present (%d bytes)", size)
            return out
        tmp = out.with_suffix(".part")
        with client.stream("GET", url) as r, tmp.open("wb") as f:
            r.raise_for_status()
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
        tmp.replace(out)
    return out


def zip_bytes(records: dict[str, dict]) -> bytes:
    """Test helper: build an in-memory OSV-style zip."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, rec in records.items():
            zf.writestr(name, json.dumps(rec))
    return buf.getvalue()
