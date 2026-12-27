"""
ingestion/versions.py — OSV affected-range evaluation for PyPI.

Implements the OSV schema's ECOSYSTEM/SEMVER range semantics with PEP 440
ordering, then answers the three questions triage needs:

  is_affected(version)           exact version known (pinned / locked)
  possibly_affected(specifier)   only a range known (">=5.0")
  safe_upgrades(version)         fixed versions the patch generator may recommend
                                  (Node 4's guardrail checks its output against this)

Merged advisories carry ranges from several records (PYSEC says introduced 5.1,
GHSA says 5.1b7). Ranges are OR-ed: a version is affected if ANY range or the
explicit `versions` list says so. That is the conservative choice when sources
disagree.
"""

from __future__ import annotations

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

from ingestion.models import AffectedPackage, Range

_ZERO = Version("0")


def _v(s: str) -> Version | None:
    try:
        return _ZERO if s == "0" else Version(s)
    except InvalidVersion:
        return None


def _in_range(version: Version, rng: Range) -> bool | None:
    """OSV range walk. Returns None if the range can't be evaluated (GIT type or
    unparseable event versions) so the caller can fall back to `versions`."""
    if rng.type == "GIT":
        return None
    events: list[tuple[Version, str]] = []
    limits: list[Version] = []
    for ev in rng.events:
        for kind, raw in ev.items():
            parsed = _v(str(raw))
            if parsed is None:
                return None
            if kind == "limit":
                limits.append(parsed)
            elif kind in ("introduced", "fixed", "last_affected"):
                events.append((parsed, kind))
    if limits and all(version >= lim for lim in limits):
        return False
    # Sort by version; at equal versions apply `introduced` before `fixed`.
    order = {"introduced": 0, "last_affected": 1, "fixed": 2}
    affected = False
    for ev_version, kind in sorted(events, key=lambda e: (e[0], order[e[1]])):
        if kind == "introduced" and ev_version <= version:
            affected = True
        elif kind == "fixed" and ev_version <= version:
            affected = False
        elif kind == "last_affected" and ev_version < version:
            affected = False
    return affected


def is_affected(version: str, packages: list[AffectedPackage]) -> bool:
    """True if `version` falls in any range or the explicit versions list of any
    entry in `packages` (all entries must be for the same distribution)."""
    for pkg in packages:
        if version in pkg.versions:
            return True
    parsed = _v(version)
    if parsed is None:
        return False
    for pkg in packages:
        if any(_v(x) == parsed for x in pkg.versions if _v(x) is not None):
            return True
        for rng in pkg.ranges:
            if _in_range(parsed, rng):
                return True
    return False


def _candidate_versions(packages: list[AffectedPackage]) -> set[str]:
    out: set[str] = set()
    for pkg in packages:
        out.update(pkg.versions)
        for rng in pkg.ranges:
            if rng.type == "GIT":
                continue
            for ev in rng.events:
                for kind, raw in ev.items():
                    if kind in ("introduced", "last_affected") and raw != "0":
                        out.add(str(raw))
    return out


def possibly_affected(specifier: str, packages: list[AffectedPackage]) -> bool | None:
    """Can a version allowed by `specifier` be affected?

    Uses the explicit `versions` list when present (PYSEC records enumerate every
    affected release). Otherwise probes range boundaries, plus a version just
    below each fix for open-ended "introduced: 0" ranges. Returns None when
    there is nothing to evaluate (GIT-only ranges)."""
    try:
        spec = SpecifierSet(specifier or "")
    except InvalidSpecifier:
        return None
    candidates = _candidate_versions(packages)
    for pkg in packages:
        for f in pkg.fixed_versions():
            fv = _v(f)
            if fv is not None and fv.release:
                # Probe just below the fix: 5.3.1 -> 5.3.0.999999, 2.0 -> 1.999999
                rel = list(fv.release)
                nz = [i for i, n in enumerate(rel) if n > 0]
                if nz:
                    i = nz[-1]
                    rel = rel[: i + 1]
                    rel[i] -= 1
                    candidates.add(".".join(map(str, rel + [999999])))
    evaluable = [c for c in candidates if _v(c) is not None]
    if not evaluable:
        return None          # nothing comparable (GIT-only / empty): let the agent decide
    return any(spec.contains(c, prereleases=True) and is_affected(c, packages)
               for c in evaluable)


def safe_upgrades(current: str | None, packages: list[AffectedPackage]) -> list[str]:
    """Fixed versions (from the advisory itself) that are >= current and not
    affected by any merged range, ascending. The first is the minimal safe
    upgrade; anything not in this list must be rejected as a hallucination."""
    cur = _v(current) if current else None
    fixes = {f for p in packages for f in p.fixed_versions()}
    out = []
    for f in fixes:
        fv = _v(f)
        if fv is None or (cur is not None and fv < cur):
            continue
        if not is_affected(f, packages):
            out.append(fv)
    return [str(v) for v in sorted(out)]
