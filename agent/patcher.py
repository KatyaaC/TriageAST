"""
agent/patcher.py — turn "upgrade X to V" into a reviewable unified diff.

Edits are textual and line-scoped, so formatting, comments and ordering of the
user's manifests survive. The LLM never writes diff text: it only proposes a
version, which the guardrail validates, and this module renders it.

Supported: requirements*.txt (incl. hashes, extras, markers, continuations),
pyproject.toml (PEP 621 / PEP 735 strings, Poetry string + inline-table
forms), setup.cfg, Pipfile. Transitive deps get a constraint line appended to
the root requirements.txt. Lockfiles are never hand-edited, only flagged for
regeneration.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import InvalidSpecifier, Specifier, SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version

from analyzer.dependencies import Dependency

_HASH = re.compile(r"\s*--hash[=\s]\S+")


@dataclass
class PatchResult:
    files: dict[str, str]                         # rel path -> new full text
    notes: list[str] = field(default_factory=list)
    manual: bool = False                          # no automatic edit was possible


def rewrite_specifier(spec: str, target: str) -> tuple[str, list[str]]:
    """New PEP 440 specifier that admits `target`, keeping compatible upper bounds."""
    notes: list[str] = []
    try:
        specs = list(SpecifierSet(spec or ""))
    except InvalidSpecifier:
        return f">={target}", [f"unparseable specifier {spec!r} replaced"]
    if any(s.operator in ("==", "===") and "*" not in s.version for s in specs):
        return f"=={target}", notes
    tv = Version(target)
    keep: list[Specifier] = []
    for s in specs:
        if s.operator in (">", ">=") or (s.operator == "==" and "*" in s.version):
            continue                                 # replaced by the new lower bound
        if s.contains(tv, prereleases=True):
            keep.append(s)
        else:
            notes.append(f"dropped constraint {s} (it excluded the fixed version {target})")
    parts = [f">={target}", *sorted(str(s) for s in keep)]
    return ",".join(parts), notes


def _render_requirement(req: Requirement, new_spec: str) -> str:
    extras = f"[{','.join(sorted(req.extras))}]" if req.extras else ""
    marker = f"; {req.marker}" if req.marker else ""
    return f"{req.name}{extras}{new_spec}{marker}"


def _split_comment(line: str) -> tuple[str, str]:
    m = re.search(r"(^|\s)#", line)
    return (line[: m.start()], line[m.start():]) if m else (line, "")


def bump_requirement_line(line: str, package: str, target: str) -> tuple[str | None, list[str]]:
    """Rewrite one requirements-style line. Returns (None, notes) if it is not
    an editable requirement for `package` (VCS/URL lines need a human)."""
    body, comment = _split_comment(line.rstrip("\n"))
    had_hash = bool(_HASH.search(body))
    body = _HASH.sub("", body).rstrip(" \\")
    try:
        req = Requirement(body.strip())
    except InvalidRequirement:
        return None, []
    if canonicalize_name(req.name) != package:
        return None, []
    if req.url:
        return None, [f"{req.name} is installed from {req.url}; update the reference manually"]
    new_spec, notes = rewrite_specifier(str(req.specifier), target)
    if had_hash:
        notes.append("removed --hash pins; regenerate them (pip-compile --generate-hashes)")
    indent = line[: len(line) - len(line.lstrip())]
    out = indent + _render_requirement(req, new_spec)
    if comment:
        out += "  " + comment.strip()
    return out, notes


def _edit_requirements(text: str, package: str, target: str, lineno: int | None
                       ) -> tuple[str, list[str]]:
    lines = text.splitlines(keepends=True)
    notes: list[str] = []
    i = 0
    while i < len(lines):
        start = i
        logical = lines[i]
        while logical.rstrip("\n").endswith("\\") and i + 1 < len(lines):
            i += 1
            logical = logical.rstrip("\n")[:-1] + " " + lines[i].strip() + "\n"
        if lineno is None or start + 1 == lineno:
            new, n = bump_requirement_line(logical, package, target)
            notes += n
            if new is not None:
                nl = "\n" if lines[i].endswith("\n") else ""
                lines[start: i + 1] = [new + nl]
                i = start
        i += 1
    return "".join(lines), notes


def _poetry_constraint(old: str, target: str) -> str:
    old = old.strip()
    if old.startswith("^"):
        return f"^{target}"
    if old.startswith("~") and not old.startswith("~="):
        return f"~{target}"
    if old in ("*", ""):
        return old
    if re.match(r"^(==)?\d", old) and "," not in old and "<" not in old:
        return f"=={target}" if old.startswith("==") else target
    new, _ = rewrite_specifier(old, target)
    return new


def _edit_pyproject_like(text: str, package: str, target: str) -> tuple[str, list[str]]:
    notes: list[str] = []

    # PEP 621 / PEP 735 / Pipfile-free: PEP 508 strings anywhere in arrays
    def pep508(m: re.Match) -> str:
        q, s = m.group(1), m.group(2)
        try:
            req = Requirement(s)
        except InvalidRequirement:
            return m.group(0)
        if canonicalize_name(req.name) != package or req.url:
            return m.group(0)
        new_spec, n = rewrite_specifier(str(req.specifier), target)
        notes.extend(n)
        return f"{q}{_render_requirement(req, new_spec)}{q}"

    text = re.sub(r"""(["'])([A-Za-z0-9][A-Za-z0-9._-]*\s*(?:\[[^\]]*\])?\s*[<>=!~][^"'\n]*)\1""",
                  pep508, text)

    # Poetry / Pipfile tables: `name = "^1.2"` or `name = {version = "^1.2", ...}`
    def table_line(m: re.Match) -> str:
        raw = m.group(2)                      # key as written (may be quoted)
        name = raw.strip("\"'")
        if canonicalize_name(name) != package:
            return m.group(0)
        if m.group(4) is not None:                                # string form
            new = _poetry_constraint(m.group(4), target)
            if new in ("*", ""):
                notes.append(f"{name} is unconstrained ('*'); only the lockfile needs updating")
                return m.group(0)
            return f"{m.group(1)}{raw}{m.group(3)}\"{new}\""
        inline = m.group(5)
        vm = re.search(r"""(version\s*=\s*)(["'])([^"']*)\2""", inline)
        if not vm:
            notes.append(f"{name} has no version key (git/path/url source); update manually")
            return m.group(0)
        new = _poetry_constraint(vm.group(3), target)
        return (f"{m.group(1)}{raw}{m.group(3)}"
                + inline[: vm.start()] + f"{vm.group(1)}\"{new}\"" + inline[vm.end():])

    text = re.sub(r"""(?m)^(\s*)(["']?[A-Za-z0-9][A-Za-z0-9._-]*["']?)(\s*=\s*)"""
                  r"""(?:"([^"\n]*)"|(\{[^}\n]*\}))""",
                  table_line, text)
    return text, notes


def plan_upgrade(repo: str | Path, files: dict[str, str], dep: Dependency | None, package: str,
                 display_name: str, target: str, advisory_ids: list[str],
                 lockfiles: list[str] = ()) -> PatchResult:
    """`files` is the working copy (rel path -> text) so several packages can
    edit the same manifest in one report without conflicting diffs."""
    repo = Path(repo)
    res = PatchResult(files={})

    def read(rel: str) -> str | None:
        if rel in files:
            return files[rel]
        p = repo / rel
        return p.read_text() if p.is_file() else None

    sources = [] if dep is None else dep.sources
    manifest_sources = [s for s in sources if not s.endswith(".lock")]
    for src in manifest_sources:
        rel, _, ln = src.partition(":")
        text = read(rel)
        if text is None:
            continue
        name = Path(rel).name
        if name.endswith((".txt", ".in")):
            new, notes = _edit_requirements(text, package, target, int(ln) if ln else None)
        elif name in ("pyproject.toml", "Pipfile"):
            new, notes = _edit_pyproject_like(text, package, target)
        elif name == "setup.cfg":
            new, notes = _edit_requirements(text, package, target, None)
        else:
            continue
        res.notes += notes
        if new != text:
            res.files[rel] = new

    is_transitive = dep is not None and dep.groups <= {"transitive", "dev"} and not manifest_sources
    if not res.files and (dep is None or is_transitive):
        root_req = "requirements.txt"
        text = read(root_req)
        if text is not None:
            sep = "" if not text or text.endswith("\n") else "\n"
            res.files[root_req] = (text + sep + f"{display_name}>={target}  "
                                   f"# security pin for transitive dependency: {', '.join(advisory_ids)}\n")
            res.notes.append(f"{display_name} is transitive; pinned via a constraint line")
        else:
            res.manual = True
            res.notes.append(f"add a constraint {display_name}>={target} to your dependency manifest")
    elif not res.files:
        res.manual = True
        res.notes.append(f"could not locate an editable declaration of {display_name}; "
                         f"set it to >={target} manually")
    for lf in lockfiles:
        res.notes.append(f"regenerate {lf} after applying the diff")
    res.notes = list(dict.fromkeys(res.notes))
    return res


def unified_diff(before: dict[str, str], after: dict[str, str]) -> str:
    chunks = []
    for rel in sorted(after):
        old = before.get(rel, "")
        if old == after[rel]:
            continue
        chunks.append("".join(difflib.unified_diff(
            old.splitlines(keepends=True), after[rel].splitlines(keepends=True),
            fromfile=f"a/{rel}", tofile=f"b/{rel}")))
    return "".join(chunks)
