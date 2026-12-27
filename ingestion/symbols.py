"""
ingestion/symbols.py — which functions/attributes does an advisory make dangerous?

Tiered, highest confidence first. By default extraction STOPS at the first tier
that yields anything, so curated data is never diluted by regex guesses.

  1. osv-imports     affected[].ecosystem_specific.imports       conf 1.0
                     PyPA:  {"attribute": "ImageFont", "modules": ["PIL"]} -> PIL.ImageFont
                     Go-style {"path": ..., "symbols": [...]} also accepted
  2. text            summary/details, code fences stripped
                       qualified  `orjson.loads()` (head is the package's import name)  0.8
                       inferred   "the full_load method" -> yaml.full_load              0.5
  3. patch           functions modified by fix commits (needs a PatchFetcher)       0.7
  4. llm             Step 4 hook: any callable(Advisory) -> list[str]               0.4

Tier 1 is rare in practice: 12 of 7,948 PyPA records carry imports (Dec 2026).
On that full database: 6 groups resolve via imports, 377 via qualified text,
2,625 via inferred text, 3,506 need patches/LLM. Hence tiers 2-4.

Text and patch both run in tier 2+ (when no imports exist) because they
answer different questions: text names the PUBLIC API users call
(yaml.full_load); the patch names the INTERNAL function that was broken
(yaml.constructor.FullConstructor.set_python_instance_state). Reachability
needs the former; patch symbols are evidence for the agent.
"""

from __future__ import annotations

import builtins
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Protocol

from analyzer.dependencies import imports_for_distribution
from ingestion.models import SOURCE_CONFIDENCE, Advisory, VulnerableSymbol

log = logging.getLogger(__name__)

_BUILTINS = frozenset(dir(builtins))
_STOP_CAMEL = frozenset({
    "GitHub", "GitLab", "JavaScript", "TypeScript", "PyPI", "OpenSSL", "PoC", "DoS",
    "NodeJS", "MacOS", "WordPress", "YouTube", "PostgreSQL", "MySQL", "MongoDB",
    "BitBucket", "LinkedIn", "PayPal", "PowerShell", "FastAPI", "OpenAI", "ReDoS", "RegEx",
    "JavaScript", "NodeJs", "PyCharm", "CloudFlare", "GraphQL", "WebSocket", "OAuth",
})
_CODE_FENCE = re.compile(r"```.*?(```|$)", re.DOTALL)
_DOTTED = re.compile(r"(?<![\w./-])([A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)+)(\s*\()?")
_CALL = re.compile(r"(?<![\w.])([A-Za-z_]\w*)\s*\(\)")
_CAMEL = re.compile(r"(?<![\w.])([A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+)(?![\w.])")
_SNAKE_NOUN = re.compile(r"(?<![\w.])([a-z][a-z0-9]*_[a-z0-9_]+)`?\s+(?:method|function|api|call|"
                         r"loader|constructor|helper|endpoint)\b", re.IGNORECASE)
_URLISH = re.compile(r"https?://\S+|\b[\w-]+\.(?:com|org|io|net|py|html|md|txt|json)\b")


_EXCEPTION_LIKE = re.compile(r"(Error|Exception|Warning)s?$")


def _plausible_api(name: str) -> bool:
    """Inferred names only: drop exceptions and private helpers, which users
    never call directly and the call graph therefore can't match."""
    last = name.rsplit(".", 1)[-1]
    return not last.startswith("_") and not _EXCEPTION_LIKE.search(last)


def _mk(symbol: str, package: str, source: str, evidence: str = "") -> VulnerableSymbol:
    return VulnerableSymbol(symbol, package, source, SOURCE_CONFIDENCE[source], evidence)


# --------------------------------------------------------------------------- #
# Tier 1: ecosystem_specific.imports
# --------------------------------------------------------------------------- #

def from_osv_imports(adv: Advisory) -> list[VulnerableSymbol]:
    out: list[VulnerableSymbol] = []
    for pkg in adv.affected:
        for entry in pkg.imports:
            if not isinstance(entry, dict):
                continue
            if "attribute" in entry or "modules" in entry:          # PyPA format
                attr = (entry.get("attribute") or "").strip()
                for mod in entry.get("modules") or []:
                    sym = f"{mod}.{attr}" if attr else mod
                    out.append(_mk(sym, pkg.name, "osv-imports", f"{mod}:{attr}"))
            elif "path" in entry:                                    # Go-style
                syms = entry.get("symbols") or []
                if not syms:
                    out.append(_mk(entry["path"], pkg.name, "osv-imports"))
                for s in syms:
                    out.append(_mk(f"{entry['path']}.{s}", pkg.name, "osv-imports"))
    return out


# --------------------------------------------------------------------------- #
# Tier 2: advisory text
# --------------------------------------------------------------------------- #

def _package_tokens(package: str) -> set[str]:
    """Names that refer to the product, not an API (PyJWT, pyjwt, PyYAML)."""
    return {package.lower(), package.replace("-", "").lower()}


def from_text(adv: Advisory) -> list[VulnerableSymbol]:
    text = f"{adv.summary}\n{adv.details}"
    text = _CODE_FENCE.sub(" ", text)          # PoCs and tracebacks are noise
    text = _URLISH.sub(" ", text)
    out: list[VulnerableSymbol] = []

    for pkg in adv.affected:
        imports = imports_for_distribution(pkg.name)
        primary = sorted(imports, key=len)[0] if imports else pkg.name.replace("-", "_")
        product = _package_tokens(pkg.name)
        seen: set[str] = set()

        def add(sym: str, source: str) -> None:
            if source == "text-inferred" and not _plausible_api(sym):
                return
            if sym not in seen:
                seen.add(sym)
                out.append(_mk(sym, pkg.name, source))

        for m in _DOTTED.finditer(text):
            dotted, is_call = m.group(1), bool(m.group(2))
            head, *rest = dotted.split(".")
            if head in imports or any(dotted.startswith(i + ".") for i in imports):
                add(dotted, "text-qualified")
            elif head[0].isupper() and head not in _STOP_CAMEL and (is_call or len(rest) == 1):
                # PyJWT.decode() / PyJWKClient.get_signing_key -> jwt.PyJWT.decode
                add(f"{primary}.{dotted}", "text-inferred")
            # Anything else dotted (marshal.loads in a fickling advisory) belongs
            # to ANOTHER package: never attribute it to this one.

        for m in _CALL.finditer(text):
            name = m.group(1)
            if name not in _BUILTINS and name.lower() not in product and name not in imports:
                add(f"{primary}.{name}", "text-inferred")

        for m in _SNAKE_NOUN.finditer(text):
            add(f"{primary}.{m.group(1)}", "text-inferred")

        for m in _CAMEL.finditer(text):
            name = m.group(1)
            if name not in _STOP_CAMEL and name.lower() not in product:
                add(f"{primary}.{name}", "text-inferred")
    return out


# --------------------------------------------------------------------------- #
# Tier 3: fix-commit diffs
# --------------------------------------------------------------------------- #

_DEF = re.compile(r"^(\s*)(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(")
_CLASS = re.compile(r"^(\s*)class\s+([A-Za-z_]\w*)")
_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@ ?(.*)$")
_TEST_PATH = re.compile(r"(^|/)(tests?|testing|docs?|examples?|benchmarks?)/|(^|/)test_[^/]*\.py$|"
                        r"_test\.py$|(^|/)conftest\.py$|(^|/)setup\.py$")
_SRC_PREFIXES = ("src", "lib", "lib3", "python", "py", "pysrc")


def path_to_module(path: str, import_names: Iterable[str]) -> str | None:
    parts = path.removesuffix(".py").split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    names = set(import_names)
    for i, p in enumerate(parts):
        if p in names:
            return ".".join(parts[i:])
    while parts and parts[0] in _SRC_PREFIXES:
        parts = parts[1:]
    return ".".join(parts) or None


@dataclass
class _Scope:
    cls: str | None = None
    cls_indent: int = -1
    func: str | None = None
    func_indent: int = -1
    func_is_new: bool = False


def changed_functions(diff: str) -> dict[str, set[str]]:
    """Parse a unified diff -> {file_path: {"Class.method", "func", ...}} for
    functions that EXISTED before the fix and had lines changed.

    Git's default hunk header names the nearest unindented line, which for
    methods is the *class* (`@@ ... @@ class FullConstructor(...)`), so the
    enclosing def is tracked from the hunk body. Functions whose `def` line is
    only added (+) are new helpers introduced by the fix, absent in vulnerable
    versions, and are skipped."""
    result: dict[str, set[str]] = {}
    path: str | None = None
    sc = _Scope()
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            m = re.search(r" b/(.+)$", line)
            path = m.group(1) if m else None
            sc = _Scope()
            continue
        if path is None or not path.endswith(".py") or _TEST_PATH.search(path):
            continue
        if line.startswith(("+++", "---", "index ")):
            continue
        h = _HUNK.match(line)
        if h:
            ctx = h.group(1)
            cm, dm = _CLASS.match(ctx), _DEF.match(ctx)
            if cm and len(cm.group(1)) == 0:
                if sc.cls != cm.group(2):
                    sc = _Scope(cls=cm.group(2), cls_indent=0)
                # same class as the previous hunk: keep the carried-over def (heuristic)
            elif dm:
                indent = len(dm.group(1))
                sc.func, sc.func_indent, sc.func_is_new = dm.group(2), indent, False
                if indent == 0:
                    sc.cls = None
            continue
        if not line or line[0] not in " +-":
            continue
        marker, body = line[0], line[1:]
        if not body.strip():
            continue
        indent = len(body) - len(body.lstrip())

        cm = _CLASS.match(body)
        if cm and marker != "-":
            sc.cls, sc.cls_indent = cm.group(2), indent
            sc.func, sc.func_indent = None, -1
            continue
        dm = _DEF.match(body)
        if dm:
            if marker == "-":                          # old signature: definitely pre-existing
                sc.func, sc.func_indent, sc.func_is_new = dm.group(2), indent, False
                _record(result, path, sc)
                continue
            sc.func, sc.func_indent = dm.group(2), indent
            sc.func_is_new = marker == "+"
            # `+def f(` right after `-def f(` is a signature change, not a new function
            if marker == "+" and path in result and _qual(sc) in result[path]:
                sc.func_is_new = False
            if indent <= sc.cls_indent:
                sc.cls = None
            continue
        if indent <= sc.func_indent and marker != "-":
            sc.func, sc.func_indent = None, -1       # dedented out of the function
        if marker in "+-" and sc.func and not sc.func_is_new:
            _record(result, path, sc)
    return result


def _qual(sc: _Scope) -> str:
    return f"{sc.cls}.{sc.func}" if sc.cls and sc.func_indent > sc.cls_indent else sc.func or ""


def _record(result: dict[str, set[str]], path: str, sc: _Scope) -> None:
    q = _qual(sc)
    if q:
        result.setdefault(path, set()).add(q)


class PatchFetcher(Protocol):
    def __call__(self, url: str) -> str | None: ...


class GitHubPatchFetcher:
    """Fetch `<commit|pull URL>.patch` from GitHub with an on-disk cache, so
    a Colab restart never refetches. Polite delay between network calls."""

    def __init__(self, cache_dir: str | Path, token: str | None = None,
                 delay: float = 0.5, timeout: float = 20.0) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.token, self.delay, self.timeout = token, delay, timeout
        self._client = None

    def __call__(self, url: str) -> str | None:
        m = re.match(r"https?://github\.com/([^/]+)/([^/]+)/(commit|pull)/([0-9a-fA-F]+|\d+)", url)
        if not m:
            return None
        patch_url = f"https://github.com/{m.group(1)}/{m.group(2)}/{m.group(3)}/{m.group(4)}.patch"
        key = hashlib.sha1(patch_url.encode()).hexdigest()
        cached = self.cache_dir / f"{key}.patch"
        if cached.exists():
            return cached.read_text(errors="replace") or None
        import httpx
        if self._client is None:
            headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
            self._client = httpx.Client(timeout=self.timeout, follow_redirects=True, headers=headers)
        try:
            r = self._client.get(patch_url)
            text = r.text if r.status_code == 200 else ""
        except Exception as e:  # network blips must not kill ingestion
            log.debug("patch fetch failed %s: %s", patch_url, e)
            return None
        finally:
            time.sleep(self.delay)
        cached.write_text(text)          # cache misses too (empty file)
        return text or None


def from_patches(adv: Advisory, fetch: PatchFetcher, max_commits: int = 5) -> list[VulnerableSymbol]:
    out: list[VulnerableSymbol] = []
    pkgs = adv.affected
    if not pkgs:
        return out
    for url in adv.fix_commits()[:max_commits]:
        diff = fetch(url)
        if not diff:
            continue
        for path, funcs in changed_functions(diff).items():
            for pkg in pkgs:
                imports = imports_for_distribution(pkg.name)
                mod = path_to_module(path, imports)
                if not mod or mod.split(".")[0] not in imports:
                    continue
                for f in sorted(funcs):
                    out.append(_mk(f"{mod}.{f}", pkg.name, "patch", url.rsplit("/", 1)[-1][:12]))
    return out


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

LLMExtractor = Callable[[Advisory], list[str]]


def extract_symbols(adv: Advisory, fetch: PatchFetcher | None = None,
                    llm: LLMExtractor | None = None, exhaustive: bool = False
                    ) -> list[VulnerableSymbol]:
    """Populate `adv.symbols` and return them. Stops at the first tier with
    results unless `exhaustive=True`."""
    found = from_osv_imports(adv)
    if found and not exhaustive:
        adv.symbols = found
        return found
    found += from_text(adv)
    if fetch is not None:
        found += from_patches(adv, fetch)
    if (not found or exhaustive) and llm is not None:
        pkg = adv.packages[0] if adv.packages else ""
        found += [_mk(s, pkg, "llm") for s in llm(adv)]
    adv.symbols = found
    return found


def symbol_coverage(advisories: Iterable[Advisory]) -> dict[str, int]:
    """Counts by best source, for the ingestion report."""
    counts: dict[str, int] = {}
    for a in advisories:
        best = a.best_symbols()
        key = best[0].source if best else "none"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def dumps(symbols: list[VulnerableSymbol]) -> str:
    return json.dumps([s.__dict__ for s in symbols], indent=2)
