"""
analyzer/dependencies.py — what a repo depends on, at which versions, and
which PyPI distribution each import statement belongs to.

   manifests ─────────────┐                    ┌── lockfiles ──────────┐
   requirements*.txt       │                    │ poetry.lock  uv.lock  │
   pyproject.toml          ├─▶ Dependency  ◀────┤ pdm.lock Pipfile.lock │
     PEP 621 / PEP 735     │   (canonical name, └───────────────────────┘
     [tool.poetry]         │    specifier, marker, locked version)
   setup.cfg  Pipfile      ┘
                                    │
   call_graph.ThirdPartyImport ─────┴─▶ link_imports() ─▶ ImportResolution
   ("yaml", "cv2", "google.cloud.storage")               ("PyYAML", declared=True)

Version confidence matters downstream. An advisory affecting `PyYAML < 5.4`
gives a definite answer for `PyYAML==5.3.1` (pinned) or a lockfile entry
(locked), but only "possibly affected" for `PyYAML>=5.0` (range). Every
Dependency carries that confidence so the agent can say which one it is.

Nothing here imports or executes target code: manifests are parsed as text,
and setup.py is deliberately ignored (running it would execute the repo).
"""

from __future__ import annotations

import configparser
import json
import logging
import re
import sys
import tomllib
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Literal

from packaging.markers import InvalidMarker, Marker, UndefinedEnvironmentName, default_environment
from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.utils import (InvalidSdistFilename, InvalidWheelFilename, canonicalize_name,
                             parse_sdist_filename, parse_wheel_filename)
from packaging.version import InvalidVersion, Version

from analyzer.import_map import DIST_TO_IMPORTS, IMPORT_TO_DISTS, namespace_candidates

log = logging.getLogger(__name__)

EXCLUDED_DIRS = frozenset({
    ".git", ".venv", "venv", "env", "node_modules", "site-packages", "__pycache__",
    "build", "dist", ".tox", ".nox", ".eggs", "tests", "test", "docs", "examples",
})
MAX_DEPTH = 3                 # monorepos: backend/requirements.txt, services/api/pyproject.toml
LOCKFILES_TOML = ("poetry.lock", "uv.lock", "pdm.lock")

Confidence = Literal["locked", "pinned", "range", "unknown"]
Kind = Literal["registry", "vcs", "url", "path"]


# --------------------------------------------------------------------------- #
# Target environment (for PEP 508 marker evaluation)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class TargetEnv:
    """The environment the *scanned* repo runs in — not the analyzer's own
    (which in Colab is Linux + whatever Python Colab ships)."""
    python_version: str = "3.11"
    sys_platform: str = "linux"
    platform_system: str = "Linux"
    os_name: str = "posix"
    platform_machine: str = "x86_64"
    implementation_name: str = "cpython"

    def marker_env(self) -> dict[str, str]:
        env = dict(default_environment())
        env.update(
            python_version=self.python_version,
            python_full_version=f"{self.python_version}.0",
            sys_platform=self.sys_platform, platform_system=self.platform_system,
            os_name=self.os_name, platform_machine=self.platform_machine,
            implementation_name=self.implementation_name,
            platform_python_implementation="CPython",
            extra="",
        )
        return env


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #

@dataclass
class Dependency:
    name: str                              # PEP 503 canonical: "pyyaml"
    display_name: str                      # as written: "PyYAML"
    specifier: str = ""                    # PEP 440, "" = any version
    extras: tuple[str, ...] = ()
    marker: str | None = None
    marker_applies: bool = True            # False: never installed on TargetEnv
    groups: set[str] = field(default_factory=lambda: {"main"})
    sources: list[str] = field(default_factory=list)    # "pyproject.toml", "requirements.txt:7"
    kind: Kind = "registry"
    url: str | None = None
    locked_version: str | None = None
    lock_source: str | None = None

    @property
    def pinned_version(self) -> str | None:
        try:
            specs = list(SpecifierSet(self.specifier))
        except InvalidSpecifier:
            return None
        if len(specs) == 1 and specs[0].operator in ("==", "===") and "*" not in specs[0].version:
            return specs[0].version
        return None

    @property
    def resolved_version(self) -> str | None:
        return self.locked_version or self.pinned_version

    @property
    def confidence(self) -> Confidence:
        if self.locked_version:
            return "locked"
        if self.pinned_version:
            return "pinned"
        if self.kind != "registry":
            return "unknown"
        return "range"

    def could_be(self, version: str) -> bool:
        """Is `version` allowed by what we know? Used to intersect with advisory
        affected ranges when there is no exact version."""
        if self.resolved_version:
            return _safe_version(self.resolved_version) == _safe_version(version)
        try:
            return SpecifierSet(self.specifier).contains(version, prereleases=True)
        except (InvalidSpecifier, InvalidVersion):
            return True    # unknown constraint: can't rule it out

    def to_dict(self) -> dict:
        d = asdict(self)
        d["groups"] = sorted(self.groups)
        d.update(pinned_version=self.pinned_version, resolved_version=self.resolved_version,
                 confidence=self.confidence)
        return d


@dataclass
class ImportResolution:
    import_name: str                 # the key that matched: "yaml", "google.cloud.storage"
    distribution: str | None         # canonical dist name, or None if unknown
    candidates: list[str]            # every plausible dist, best first
    declared: bool                   # found among the repo's declared dependencies
    method: str                      # curated | namespace | env-metadata | identity | unknown


@dataclass
class DependencyReport:
    repo: str
    dependencies: dict[str, Dependency]
    manifests: list[str]
    lockfiles: list[str]
    warnings: list[str]
    target_env: TargetEnv

    def get(self, dist: str) -> Dependency | None:
        return self.dependencies.get(canonicalize_name(dist))

    def runtime(self) -> list[Dependency]:
        """Deps that actually ship: main group and marker applies."""
        return [d for d in self.dependencies.values() if "main" in d.groups and d.marker_applies]

    def to_dict(self) -> dict:
        return {
            "repo": self.repo, "manifests": self.manifests, "lockfiles": self.lockfiles,
            "warnings": self.warnings, "target_env": asdict(self.target_env),
            "dependencies": {k: v.to_dict() for k, v in sorted(self.dependencies.items())},
        }


def _safe_version(v: str) -> Version | str:
    try:
        return Version(v)
    except InvalidVersion:
        return v


# --------------------------------------------------------------------------- #
# Poetry constraint syntax -> PEP 440
# --------------------------------------------------------------------------- #

_POETRY_TOKEN = re.compile(r"^(\^|~(?!=)|~=|==|!=|>=|<=|>|<|=)?\s*(.+)$")


def _release(v: str) -> list[int]:
    nums = []
    for p in v.split("."):
        m = re.match(r"\d+", p)
        if not m:
            break
        nums.append(int(m.group()))
    return nums


def _caret(v: str) -> str:
    """^1.2.3 -> >=1.2.3,<2.0.0 ; ^0.2.3 -> >=0.2.3,<0.3.0 ; ^0.0.3 -> >=0.0.3,<0.0.4"""
    rel = _release(v) or [0]
    idx = next((i for i, n in enumerate(rel) if n != 0), len(rel) - 1)
    upper = rel[: idx + 1]
    upper[-1] += 1
    upper += [0] * (len(rel) - len(upper))
    return f">={v},<{'.'.join(map(str, upper))}"


def _tilde(v: str) -> str:
    """~1.2.3 -> >=1.2.3,<1.3.0 ; ~1.2 -> >=1.2,<1.3 ; ~1 -> >=1,<2"""
    rel = _release(v) or [0]
    keep = rel[:2] if len(rel) >= 2 else rel[:1]
    keep[-1] += 1
    return f">={v},<{'.'.join(map(str, keep))}"


def poetry_to_pep440(constraint: str) -> str:
    """Convert a Poetry version constraint to a PEP 440 specifier string.
    Raises ValueError for `||` unions, which PEP 440 cannot express."""
    c = constraint.strip()
    if c in ("", "*"):
        return ""
    if "||" in c:
        raise ValueError(f"union constraint not representable in PEP 440: {c!r}")
    out: list[str] = []
    for tok in re.split(r"\s*,\s*|\s+(?=[<>=!~^])", c):
        tok = tok.strip()
        if not tok or tok == "*":
            continue
        m = _POETRY_TOKEN.match(tok)
        if not m:
            raise ValueError(f"bad constraint {tok!r}")
        op, ver = m.group(1) or "", m.group(2).strip()
        if op == "^":
            out.append(_caret(ver))
        elif op == "~":
            out.append(_tilde(ver))
        elif op in ("", "="):
            out.append(f"=={ver}")
        else:
            out.append(f"{op}{ver}")
    spec = ",".join(out)
    SpecifierSet(spec)  # validate
    return spec


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #

_HASH_OPT = re.compile(r"\s+--(hash|config-settings|global-option|install-option)[=\s]\S+")
_COMMENT = re.compile(r"(^|\s)#.*$")
_EGG = re.compile(r"[#&]egg=([A-Za-z0-9_.\-]+)")
_SKIP_OPTS = ("-i", "--index-url", "--extra-index-url", "-f", "--find-links",
              "--trusted-host", "--pre", "--no-binary", "--only-binary",
              "--prefer-binary", "--require-hashes", "--use-feature", "--no-index")


class DependencyParser:
    def __init__(self, repo: str | Path, target_env: TargetEnv | None = None,
                 max_depth: int = MAX_DEPTH) -> None:
        self.repo = Path(repo).resolve()
        if not self.repo.is_dir():
            raise NotADirectoryError(self.repo)
        self.env = target_env or TargetEnv()
        self._marker_env = self.env.marker_env()
        self.max_depth = max_depth
        self.deps: dict[str, Dependency] = {}
        self.manifests: list[str] = []
        self.lockfiles: list[str] = []
        self.warnings: list[str] = []
        self._visited: set[Path] = set()
        self._constraints: dict[str, str] = {}

    # ---- entry point ------------------------------------------------------- #

    def parse(self) -> DependencyReport:
        files = self._discover()
        for f in files:
            name = f.name
            if name == "pyproject.toml":
                self._parse_pyproject(f)
            elif name == "setup.cfg":
                self._parse_setup_cfg(f)
            elif name == "Pipfile":
                self._parse_pipfile(f)
            elif name.endswith(".txt") or name.endswith(".in"):
                self._parse_requirements(f, group=self._req_group(f))
        # Lockfiles last: they refine versions of what manifests declared and
        # add transitive deps the manifests never mention.
        for f in files:
            if f.name in LOCKFILES_TOML:
                self._parse_toml_lock(f)
            elif f.name == "Pipfile.lock":
                self._parse_pipfile_lock(f)
        for name, spec in self._constraints.items():
            if name in self.deps and not self.deps[name].specifier:
                self.deps[name].specifier = spec
        return DependencyReport(str(self.repo), self.deps, self.manifests, self.lockfiles,
                                self.warnings, self.env)

    # ---- discovery ------------------------------------------------------------- #

    def _discover(self) -> list[Path]:
        wanted = {"pyproject.toml", "setup.cfg", "Pipfile", "Pipfile.lock", *LOCKFILES_TOML}
        out: list[Path] = []
        for path in sorted(self.repo.rglob("*")):
            rel = path.relative_to(self.repo)
            if len(rel.parts) - 1 > self.max_depth or not path.is_file():
                continue
            if any(p in EXCLUDED_DIRS or p.startswith(".") for p in rel.parts[:-1]):
                continue
            n = path.name
            is_req = (n.startswith("requirements") and n.endswith((".txt", ".in"))) or \
                     (rel.parent.name == "requirements" and n.endswith(".txt"))
            if n in wanted or is_req:
                out.append(path)
        # Prefer compiled .txt over .in when both exist (pip-tools)
        txt = {p.with_suffix("") for p in out if p.suffix == ".txt"}
        return [p for p in out if not (p.suffix == ".in" and p.with_suffix("") in txt)]

    def _rel(self, p: Path) -> str:
        try:
            return p.relative_to(self.repo).as_posix()
        except ValueError:
            return p.as_posix()

    @staticmethod
    def _req_group(p: Path) -> str:
        stem = p.stem.lower()
        for tag in ("dev", "test", "lint", "doc", "ci"):
            if tag in stem:
                return "dev"
        return "main"

    # ---- merge ------------------------------------------------------------------- #

    def _marker_applies(self, marker: Marker | None) -> bool:
        if marker is None:
            return True
        try:
            return marker.evaluate(self._marker_env)
        except UndefinedEnvironmentName:
            return True

    def _add(self, dep: Dependency) -> None:
        existing = self.deps.get(dep.name)
        if existing is None:
            self.deps[dep.name] = dep
            return
        existing.sources.extend(s for s in dep.sources if s not in existing.sources)
        existing.groups |= dep.groups
        if "main" in existing.groups:
            existing.groups.discard("dev")  # runtime wins if declared anywhere as runtime
        existing.extras = tuple(sorted(set(existing.extras) | set(dep.extras)))
        existing.marker_applies = existing.marker_applies or dep.marker_applies
        # Keep the tightest knowledge: exact pin > range > nothing
        if dep.pinned_version and not existing.pinned_version:
            existing.specifier = dep.specifier
        elif dep.specifier and not existing.specifier:
            existing.specifier = dep.specifier
        elif dep.specifier and existing.specifier and dep.specifier != existing.specifier \
                and not existing.pinned_version:
            existing.specifier = ",".join(sorted({*existing.specifier.split(","),
                                                  *dep.specifier.split(",")}))
        if dep.kind != "registry" and existing.kind == "registry":
            existing.kind, existing.url = dep.kind, dep.url

    def _from_requirement(self, req: Requirement, source: str, group: str) -> Dependency:
        kind: Kind = "registry"
        if req.url:
            kind = "vcs" if req.url.startswith(("git+", "hg+", "svn+", "bzr+")) else \
                   "path" if req.url.startswith("file:") else "url"
        return Dependency(
            name=canonicalize_name(req.name), display_name=req.name,
            specifier=str(req.specifier), extras=tuple(sorted(req.extras)),
            marker=str(req.marker) if req.marker else None,
            marker_applies=self._marker_applies(req.marker),
            groups={group}, sources=[source], kind=kind, url=req.url)

    def _add_pep508(self, text: str, source: str, group: str) -> None:
        try:
            req = Requirement(text)
        except InvalidRequirement as e:
            self.warnings.append(f"{source}: unparseable requirement {text!r} ({e})")
            return
        self._add(self._from_requirement(req, source, group))

    # ---- requirements.txt ----------------------------------------------------------- #

    def _parse_requirements(self, path: Path, group: str, constraints: bool = False) -> None:
        path = path.resolve()
        if path in self._visited:
            return
        self._visited.add(path)
        if not path.is_file():
            self.warnings.append(f"referenced file not found: {self._rel(path)}")
            return
        rel = self._rel(path)
        self.manifests.append(rel)

        logical: list[tuple[int, str]] = []
        buf, start = "", 0
        for i, raw in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if not buf:
                start = i
            line = raw.rstrip()
            if line.endswith("\\"):
                buf += line[:-1] + " "
                continue
            buf += line
            logical.append((start, buf))
            buf = ""
        if buf:
            logical.append((start, buf))

        for lineno, line in logical:
            line = _COMMENT.sub("", line).strip()
            if not line:
                continue
            src = f"{rel}:{lineno}"
            line = _HASH_OPT.sub("", " " + line).strip()

            if line.startswith(("-r ", "--requirement", "-c ", "--constraint")):
                is_c = line.startswith(("-c", "--constraint"))
                target = re.split(r"[\s=]", line, maxsplit=1)[1].strip()
                self._parse_requirements(path.parent / target, group, constraints=is_c)
                continue
            if line.startswith(_SKIP_OPTS):
                continue
            editable = line.startswith(("-e ", "--editable"))
            if editable:
                line = re.split(r"[\s=]", line, maxsplit=1)[1].strip()

            dep = self._parse_req_line(line, src, group)
            if dep is None:
                continue
            if constraints:
                if dep.specifier:
                    self._constraints[dep.name] = dep.specifier
                continue
            self._add(dep)

    def _parse_req_line(self, line: str, src: str, group: str) -> Dependency | None:
        # VCS / URL with #egg=name
        if re.match(r"^(git|hg|svn|bzr)\+", line) or (line.startswith(("http://", "https://"))
                                                     and "#egg=" in line):
            m = _EGG.search(line)
            if not m:
                self.warnings.append(f"{src}: VCS/URL requirement without #egg= name: {line}")
                return None
            kind: Kind = "url" if line.startswith("http") else "vcs"
            return Dependency(canonicalize_name(m.group(1)), m.group(1), groups={group},
                              sources=[src], kind=kind, url=line)
        # Direct wheel / sdist file or URL: name and version live in the filename
        fname = line.rsplit("/", 1)[-1].split("#")[0].split("?")[0]
        if fname.endswith((".whl", ".tar.gz", ".zip")) and ("/" in line or line.startswith(".")
                                                             or fname == line):
            try:
                if fname.endswith(".whl"):
                    name, ver, *_ = parse_wheel_filename(fname)
                else:
                    name, ver = parse_sdist_filename(fname)
                return Dependency(canonicalize_name(name), str(name), specifier=f"=={ver}",
                                  groups={group}, sources=[src],
                                  kind="url" if "://" in line else "path", url=line)
            except (InvalidWheelFilename, InvalidSdistFilename):
                pass
        # Local paths (". ", "./pkg", "../lib") are the project itself or siblings
        if line in (".", "..") or line.startswith(("./", "../", "/", "file:")):
            return None
        try:
            return self._from_requirement(Requirement(line), src, group)
        except InvalidRequirement as e:
            self.warnings.append(f"{src}: unparseable requirement {line!r} ({e})")
            return None

    # ---- pyproject.toml ----------------------------------------------------------------- #

    def _load_toml(self, path: Path) -> dict[str, Any] | None:
        try:
            return tomllib.loads(path.read_text(errors="replace"))
        except tomllib.TOMLDecodeError as e:
            self.warnings.append(f"{self._rel(path)}: invalid TOML ({e})")
            return None

    def _parse_pyproject(self, path: Path) -> None:
        data = self._load_toml(path)
        if data is None:
            return
        rel = self._rel(path)
        found = False

        project = data.get("project", {})
        for spec in project.get("dependencies", []) or []:
            self._add_pep508(spec, rel, "main"); found = True
        for extra, specs in (project.get("optional-dependencies") or {}).items():
            for spec in specs:
                self._add_pep508(spec, rel, f"extra:{extra}"); found = True

        groups = data.get("dependency-groups") or {}            # PEP 735
        for gname in groups:
            for spec in self._expand_group(groups, gname, set()):
                g = "dev" if gname in ("dev", "test", "tests", "lint", "docs", "typing") \
                    else f"group:{gname}"
                self._add_pep508(spec, rel, g); found = True

        poetry = (data.get("tool") or {}).get("poetry") or {}
        if poetry:
            found = True
            self._parse_poetry_table(poetry.get("dependencies") or {}, rel, "main")
            self._parse_poetry_table(poetry.get("dev-dependencies") or {}, rel, "dev")
            for gname, g in (poetry.get("group") or {}).items():
                self._parse_poetry_table(g.get("dependencies") or {}, rel,
                                         "dev" if gname in ("dev", "test", "lint") else gname)

        if found:
            self.manifests.append(rel)

    def _expand_group(self, groups: dict, name: str, seen: set[str]) -> list[str]:
        if name in seen:
            self.warnings.append(f"cyclic include-group: {name}")
            return []
        seen = seen | {name}
        out: list[str] = []
        for item in groups.get(name, []):
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, dict) and "include-group" in item:
                out.extend(self._expand_group(groups, item["include-group"], seen))
        return out

    def _parse_poetry_table(self, table: dict, src: str, group: str) -> None:
        for raw_name, spec in table.items():
            if raw_name.lower() == "python":
                continue
            if isinstance(spec, list):  # multiple-constraint form, pick the one for TargetEnv
                spec = next((s for s in spec if self._poetry_python_ok(s)), spec[0] if spec else "*")
            dep = self._poetry_dep(raw_name, spec, src, group)
            if dep is not None:
                self._add(dep)

    def _poetry_python_ok(self, spec: Any) -> bool:
        if not isinstance(spec, dict) or "python" not in spec:
            return True
        try:
            return SpecifierSet(poetry_to_pep440(spec["python"])).contains(
                self.env.python_version + ".0", prereleases=True)
        except (ValueError, InvalidSpecifier):
            return True

    def _poetry_dep(self, raw_name: str, spec: Any, src: str, group: str) -> Dependency | None:
        dep = Dependency(canonicalize_name(raw_name), raw_name, groups={group}, sources=[src])
        if isinstance(spec, str):
            constraint = spec
        elif isinstance(spec, dict):
            constraint = spec.get("version", "*")
            dep.extras = tuple(sorted(spec.get("extras", [])))
            if spec.get("optional"):
                dep.groups = {f"extra:{raw_name}"} if group == "main" else dep.groups
            for k in ("git", "url", "path"):
                if k in spec:
                    dep.kind = "vcs" if k == "git" else k   # type: ignore[assignment]
                    dep.url = spec[k] + (f"@{spec['rev']}" if "rev" in spec else
                                         f"@{spec['tag']}" if "tag" in spec else "")
            applies = self._poetry_python_ok(spec)
            if "markers" in spec:
                try:
                    m = Marker(spec["markers"])
                    dep.marker = str(m)
                    applies = applies and self._marker_applies(m)
                except InvalidMarker:
                    self.warnings.append(f"{src}: bad marker for {raw_name}")
            dep.marker_applies = applies
        else:
            self.warnings.append(f"{src}: unsupported spec for {raw_name}: {spec!r}")
            return None
        try:
            dep.specifier = poetry_to_pep440(str(constraint))
        except ValueError as e:
            self.warnings.append(f"{src}: {raw_name}: {e}")
        return dep

    # ---- setup.cfg / Pipfile ----------------------------------------------------------- #

    def _parse_setup_cfg(self, path: Path) -> None:
        cp = configparser.ConfigParser(interpolation=None)
        try:
            cp.read_string(path.read_text(errors="replace"))
        except configparser.Error as e:
            self.warnings.append(f"{self._rel(path)}: invalid setup.cfg ({e})")
            return
        rel = self._rel(path)
        found = False
        if cp.has_option("options", "install_requires"):
            for line in cp.get("options", "install_requires").splitlines():
                if line.strip():
                    self._add_pep508(line.strip(), rel, "main"); found = True
        if cp.has_section("options.extras_require"):
            for extra, val in cp.items("options.extras_require"):
                for line in val.splitlines():
                    if line.strip():
                        self._add_pep508(line.strip(), rel, f"extra:{extra}"); found = True
        if found:
            self.manifests.append(rel)

    def _parse_pipfile(self, path: Path) -> None:
        data = self._load_toml(path)
        if data is None:
            return
        rel = self._rel(path)
        self.manifests.append(rel)
        for section, group in (("packages", "main"), ("dev-packages", "dev")):
            for name, spec in (data.get(section) or {}).items():
                if isinstance(spec, dict):
                    spec = {**spec, "version": spec.get("version", "*")}
                # Pipfile uses PEP 440 already ("==1.2", ">=1"), which our Poetry
                # converter passes through untouched.
                dep = self._poetry_dep(name, spec, rel, group)
                if dep is not None:
                    self._add(dep)

    # ---- lockfiles ---------------------------------------------------------------------- #

    def _apply_lock(self, name: str, version: str, source: str, dev: bool) -> None:
        cname = canonicalize_name(name)
        dep = self.deps.get(cname)
        if dep is None:
            # Transitive dependency: invisible in manifests, but just as exploitable
            dep = Dependency(cname, name, groups={"dev" if dev else "transitive"},
                             sources=[source])
            self.deps[cname] = dep
        if dep.locked_version and dep.locked_version != version:
            self.warnings.append(f"{cname}: conflicting locked versions "
                                 f"{dep.locked_version} ({dep.lock_source}) vs {version} ({source})")
            return
        dep.locked_version, dep.lock_source = version, source

    def _parse_toml_lock(self, path: Path) -> None:
        data = self._load_toml(path)
        if data is None:
            return
        rel = self._rel(path)
        self.lockfiles.append(rel)
        for pkg in data.get("package", []) or []:
            name, ver = pkg.get("name"), pkg.get("version")
            if not name or not ver:
                continue
            src = pkg.get("source")
            if isinstance(src, dict) and ("editable" in src or "virtual" in src):
                continue   # uv.lock entry for the project itself
            dev = pkg.get("category") == "dev"
            self._apply_lock(name, str(ver), rel, dev)

    def _parse_pipfile_lock(self, path: Path) -> None:
        rel = self._rel(path)
        try:
            data = json.loads(path.read_text(errors="replace"))
        except json.JSONDecodeError as e:
            self.warnings.append(f"{rel}: invalid JSON ({e})")
            return
        self.lockfiles.append(rel)
        for section, dev in (("default", False), ("develop", True)):
            for name, info in (data.get(section) or {}).items():
                ver = str(info.get("version", "")).lstrip("=")
                if ver:
                    self._apply_lock(name, ver, rel, dev)


def parse_dependencies(repo: str | Path, target_env: TargetEnv | None = None) -> DependencyReport:
    return DependencyParser(repo, target_env).parse()


# --------------------------------------------------------------------------- #
# Import name -> distribution
# --------------------------------------------------------------------------- #

@lru_cache(maxsize=1)
def _env_packages_distributions() -> dict[str, list[str]]:
    """Import->dist mapping from installed metadata (top_level.txt / RECORD).
    In Colab this covers several hundred packages for free. It describes the
    analyzer's environment, so it ranks below the curated table."""
    try:
        from importlib.metadata import packages_distributions
        return {k: list(v) for k, v in packages_distributions().items()}
    except Exception:  # pragma: no cover - broken metadata should never kill a scan
        return {}


def _dotted_prefixes(module: str) -> list[str]:
    parts = module.split(".")
    return [".".join(parts[:i]) for i in range(len(parts), 0, -1)]


def candidate_distributions(module: str, use_env: bool = True) -> list[tuple[str, str]]:
    """All plausible (canonical_dist, method) pairs for an import path, best first."""
    out: list[tuple[str, str]] = []

    def push(dist: str, method: str) -> None:
        c = canonicalize_name(dist)
        if c not in (d for d, _ in out):
            out.append((c, method))

    for prefix in _dotted_prefixes(module):
        for d in IMPORT_TO_DISTS.get(prefix, ()):
            push(d, "curated")
    for d in namespace_candidates(module):
        push(d, "namespace")
    top = module.split(".")[0]
    if use_env:
        for d in _env_packages_distributions().get(top, []):
            push(d, "env-metadata")
    for d in (top, f"python-{top}", f"py{top}", f"{top}-python", f"django-{top}", f"flask-{top}"):
        push(d, "identity")
    return out


def resolve_import(module: str, declared: Iterable[str] = (), use_env: bool = True
                   ) -> ImportResolution:
    """Map an import path to its distribution, preferring what the repo declares.

    Declared-first ordering is what makes `cv2` resolve to opencv-python-headless
    in a repo that declares the headless build, and `jwt` to python-jwt in a repo
    that uses that (different, separately-advised) library."""
    declared_set = {canonicalize_name(d) for d in declared}
    cands = candidate_distributions(module, use_env)
    names = [d for d, _ in cands]
    for dist, method in cands:
        if dist in declared_set:
            return ImportResolution(module, dist, names, True, method)
    # Not declared: transitive or missing from manifests. Best non-speculative guess.
    for dist, method in cands:
        if method != "identity":
            return ImportResolution(module, dist, names, False, method)
    top = canonicalize_name(module.split(".")[0])
    return ImportResolution(module, top, names, False, "identity")


def imports_for_distribution(dist: str, report_links: dict[str, ImportResolution] | None = None
                             ) -> set[str]:
    """Reverse direction for the agent: advisory says "PyYAML" -> look for `yaml.*`
    sinks in the call graph."""
    c = canonicalize_name(dist)
    out = set(DIST_TO_IMPORTS.get(c, set()))
    if report_links:
        out |= {r.import_name.split(".")[0] if r.import_name.split(".")[0] not in ("google", "azure")
                else r.import_name for r in report_links.values() if r.distribution == c}
    for imp, dists in _env_packages_distributions().items():
        if any(canonicalize_name(d) == c for d in dists):
            out.add(imp)
    if not out:
        out.add(c.replace("-", "_"))
    return out


@dataclass
class LinkReport:
    resolutions: dict[str, ImportResolution]     # import path -> resolution
    undeclared: list[str]                        # imported, not in any manifest
    unused: list[str]                            # declared runtime deps never imported

    def distribution_of(self, module: str) -> str | None:
        r = self.resolutions.get(module)
        return r.distribution if r else None


def link_imports(report: DependencyReport, imports: Iterable[Any], use_env: bool = True
                 ) -> LinkReport:
    """`imports`: call_graph.ThirdPartyImport objects or plain dotted strings."""
    declared = list(report.dependencies)
    modules: set[str] = set()
    for imp in imports:
        mod = getattr(imp, "module", imp)
        top = mod.split(".")[0]
        # Keep the full dotted path only for namespace families; otherwise the top level is the key
        modules.add(".".join(mod.split(".")[:3]) if top in ("google", "azure", "zope", "backports",
                                                            "jaraco", "ruamel") else top)
    res = {m: resolve_import(m, declared, use_env) for m in sorted(modules)}
    used = {r.distribution for r in res.values() if r.declared}
    undeclared = sorted(m for m, r in res.items() if not r.declared)
    unused = sorted(d.name for d in report.runtime()
                    if d.name not in used and d.groups == {"main"})
    return LinkReport(res, undeclared, unused)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Parse dependency manifests and link imports.")
    ap.add_argument("repo")
    ap.add_argument("--python", default="3.11", help="target Python version for markers")
    ap.add_argument("--platform", default="linux", choices=["linux", "darwin", "win32"])
    ap.add_argument("--link", action="store_true", help="also run the call-graph import scan")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    system = {"linux": "Linux", "darwin": "Darwin", "win32": "Windows"}[args.platform]
    env = TargetEnv(python_version=args.python, sys_platform=args.platform, platform_system=system,
                    os_name="nt" if args.platform == "win32" else "posix")
    report = parse_dependencies(args.repo, env)
    link = None
    if args.link:
        from analyzer.call_graph import CallGraph
        link = link_imports(report, CallGraph.build(args.repo).third_party_imports)

    if args.json:
        out = report.to_dict()
        if link:
            out["imports"] = {k: asdict(v) for k, v in link.resolutions.items()}
            out["undeclared_imports"], out["unused_dependencies"] = link.undeclared, link.unused
        print(json.dumps(out, indent=2))
        return 0

    print(f"Manifests: {', '.join(report.manifests) or '-'}")
    print(f"Lockfiles: {', '.join(report.lockfiles) or '-'}")
    print(f"{'package':28} {'version':22} {'conf':7} groups")
    for d in sorted(report.dependencies.values(), key=lambda d: d.name):
        ver = d.resolved_version or d.specifier or "*"
        flag = "" if d.marker_applies else "  (marker excludes target)"
        print(f"{d.display_name:28} {ver:22} {d.confidence:7} {','.join(sorted(d.groups))}{flag}")
    if link:
        print("\nImports:")
        for m, r in link.resolutions.items():
            tag = "declared" if r.declared else "UNDECLARED"
            print(f"  {m:24} -> {r.distribution or '?':28} [{tag}, {r.method}]")
        if link.unused:
            print(f"Declared but never imported: {', '.join(link.unused)}")
    for w in report.warnings:
        print(f"warning: {w}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
