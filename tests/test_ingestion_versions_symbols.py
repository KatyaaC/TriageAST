"""OSV range math + tiered symbol extraction."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from ingestion.dedupe import dedupe
from ingestion.models import AffectedPackage, Advisory, Range
from ingestion.osv_loader import load_advisories, parse_osv
from ingestion.symbols import (GitHubPatchFetcher, changed_functions, extract_symbols,
                               from_osv_imports, from_patches, from_text, path_to_module,
                               symbol_coverage)
from ingestion.versions import is_affected, possibly_affected, safe_upgrades

OSV = Path(__file__).parent / "fixtures" / "osv"
PATCH = (OSV / "patches" / "pyyaml-5080ba5.patch").read_text()


@pytest.fixture(scope="module")
def adv():
    out, _ = dedupe(load_advisories([OSV]))
    return {a.id: a for a in out}


def pkg(*ranges, versions=(), name="x"):
    return AffectedPackage(name, "PyPI", [Range("ECOSYSTEM", list(r)) for r in ranges], list(versions))


# --------------------------------------------------------------------------- #
# versions.py
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("version,expected", [
    ("5.0", False), ("5.1b7", True),       # only the GHSA twin says 5.1b7: union keeps it
    ("5.1", True), ("5.2b1", True), ("5.3", True), ("5.3.1", False), ("6.0", False),
])
def test_pyyaml_real_ranges(adv, version, expected):
    assert is_affected(version, adv["CVE-2020-1747"].affected) is expected


def test_last_affected_semantics(adv):
    o = adv["CVE-2026-111182"].affected        # introduced 2.0.10, last_affected 3.13.0
    assert is_affected("3.13.0", o) and not is_affected("3.13.1", o) and not is_affected("2.0.9", o)


def test_introduced_zero_and_limit():
    p = [pkg([{"introduced": "0"}, {"fixed": "1.4"}])]
    assert is_affected("0.0.1", p) and not is_affected("1.4", p)
    lim = [AffectedPackage("x", "PyPI", [Range("ECOSYSTEM", [{"introduced": "0"}, {"limit": "2.0"}])])]
    assert is_affected("1.9", lim) and not is_affected("2.0", lim)


def test_reintroduced_regression():
    p = [pkg([{"introduced": "1.0"}, {"fixed": "1.2"}, {"introduced": "1.5"}, {"fixed": "1.6"}])]
    assert [is_affected(v, p) for v in ("1.1", "1.3", "1.5.2", "1.6")] == [True, False, True, False]


def test_git_only_falls_back_to_versions_list():
    p = [AffectedPackage("x", "PyPI", [Range("GIT", [{"introduced": "abc123"}])], ["1.0"])]
    assert is_affected("1.0", p) and not is_affected("1.1", p)
    assert possibly_affected(">=1.1", [AffectedPackage("x", "PyPI", [Range("GIT", [])])]) is None


def test_safe_upgrades_respects_all_merged_ranges():
    # The fix for range 1 (1.5) is itself hit by a regression range: recommending
    # it would be a hallucinated "safe" version. Guardrail must skip to 2.0.
    p = [pkg([{"introduced": "0"}, {"fixed": "1.5"}]), pkg([{"introduced": "1.5"}, {"fixed": "2.0"}])]
    assert safe_upgrades("1.0", p) == ["2.0"]
    assert safe_upgrades("2.1", p) == []


def test_safe_upgrades_real(adv):
    assert safe_upgrades("5.2", adv["CVE-2020-1747"].affected) == ["5.3.1"]
    assert safe_upgrades("3.0", adv["CVE-2026-111182"].affected) == []   # unfixed upstream


@pytest.mark.parametrize("spec,expected", [
    ("<=5.1b7", True), (">=5.0", True), (">=5.4", False),
    ("<5.1", False),        # PEP 440: "<5.1" excludes 5.1 pre-releases, so 5.1b7 can't install
    ("<5.0", False), ("", True), ("==5.3", True),
])
def test_possibly_affected_with_versions_list(adv, spec, expected):
    assert possibly_affected(spec, adv["CVE-2020-1747"].affected) is expected


def test_possibly_affected_probes_below_fix_without_versions_list():
    p = [pkg([{"introduced": "0"}, {"fixed": "2.0"}])]
    assert possibly_affected(">=1.5,<2", p) is True       # probe 1.999999
    assert possibly_affected(">=2.0", p) is False
    assert possibly_affected("not a spec", p) is None


# --------------------------------------------------------------------------- #
# Tier 1: ecosystem_specific.imports
# --------------------------------------------------------------------------- #

def test_pypa_imports_real(adv):
    syms = from_osv_imports(adv["CVE-2026-111182"])
    assert [(s.symbol, s.source, s.confidence) for s in syms] == [("orjson.loads", "osv-imports", 1.0)]


def test_pypa_multi_module_and_go_style():
    a = Advisory("X", affected=[AffectedPackage("pillow", "PyPI", imports=[
        {"attribute": "ImageFont", "modules": ["PIL", "PIL.ImageFont"]},
        {"modules": ["PIL.ImageMath"]},
        {"path": "pkg.sub", "symbols": ["f", "C.m"]},
        "garbage"])])
    assert sorted(s.symbol for s in from_osv_imports(a)) == [
        "PIL.ImageFont", "PIL.ImageFont.ImageFont", "PIL.ImageMath", "pkg.sub.C.m", "pkg.sub.f"]


def test_imports_short_circuit_unless_exhaustive(adv):
    a = copy.deepcopy(adv["CVE-2026-111182"])
    assert {s.source for s in extract_symbols(a)} == {"osv-imports"}
    assert {s.source for s in extract_symbols(a, exhaustive=True)} >= {"osv-imports", "text-qualified"}


# --------------------------------------------------------------------------- #
# Tier 2: text
# --------------------------------------------------------------------------- #

def test_text_inferred_public_api(adv):
    got = {s.symbol: s.source for s in from_text(adv["CVE-2020-1747"])}
    assert got == {"yaml.full_load": "text-inferred", "yaml.FullLoader": "text-inferred"}


def test_text_qualified_beats_inferred(adv):
    best = adv["CVE-2026-103001"]
    extract_symbols(best)
    top = [(s.symbol, s.source) for s in best.best_symbols()[:2]]
    assert top == [("jwt.decode", "text-qualified"), ("jwt.decode_complete", "text-qualified")]
    assert not any(s.symbol.split(".")[-1].startswith("_") for s in best.symbols)  # private dropped


def test_other_packages_symbols_not_attributed(adv):
    # fickling advisory talks about marshal.loads / types.FunctionType that fickling
    # FAILS TO DETECT: those are not fickling's vulnerable API.
    syms = {s.symbol for s in from_text(adv["CVE-2025-67747"])}
    assert not any(s.startswith(("marshal", "types", "fickling.marshal")) for s in syms)
    assert "fickling.ValueErrors" not in syms and "fickling.ValueError" not in syms


def test_code_fences_ignored():
    a = Advisory("X", details="Prose.\n```python\nimport yaml\nyaml.unsafe_load(x)\n```",
                 affected=[AffectedPackage("pyyaml", "PyPI")])
    assert from_text(a) == []


# --------------------------------------------------------------------------- #
# Tier 3: patches
# --------------------------------------------------------------------------- #

def test_changed_functions_real_pyyaml_fix():
    got = changed_functions(PATCH)
    # Methods tracked from the hunk body (git's header names the class);
    # check_state_key / get_state_keys_blacklist* are NEW in the fix -> skipped;
    # UnsafeConstructor.set_python_instance_state is a NEW override -> skipped;
    # tests/ files ignored.
    assert got == {"lib/yaml/constructor.py": {"FullConstructor.set_python_instance_state"},
                   "lib3/yaml/constructor.py": {"FullConstructor.set_python_instance_state"}}


def test_changed_functions_module_level_and_signature_change():
    diff = """diff --git a/pkg/core.py b/pkg/core.py
@@ -1,6 +1,6 @@
 import os
-def run(cmd):
+def run(cmd, shell=False):
     return os.system(cmd)
@@ -20,4 +20,5 @@ def other():
     x = 1
+    y = 2
"""
    assert changed_functions(diff) == {"pkg/core.py": {"run", "other"}}


@pytest.mark.parametrize("path,expected", [
    ("lib3/yaml/constructor.py", "yaml.constructor"),
    ("src/jwt/api_jwt.py", "jwt.api_jwt"),
    ("PIL/__init__.py", "PIL"),
    ("src/unknownpkg/mod.py", "unknownpkg.mod"),
])
def test_path_to_module(path, expected):
    assert path_to_module(path, {"yaml", "jwt", "PIL"}) == expected


def test_from_patches_with_fake_fetcher(adv):
    a = adv["CVE-2020-1747"]
    calls = []

    def fetch(url):
        calls.append(url)
        return PATCH if "5080ba5" in url else None

    syms = from_patches(a, fetch)
    assert [s.symbol for s in syms] == ["yaml.constructor.FullConstructor.set_python_instance_state"] * 2
    assert len(calls) == 3 and all(s.source == "patch" for s in syms)
    best = Advisory("x", symbols=syms).best_symbols()
    assert len(best) == 1                          # lib/ and lib3/ collapse


def test_github_fetcher_uses_cache_and_rejects_non_github(tmp_path, monkeypatch):
    import hashlib
    f = GitHubPatchFetcher(tmp_path, delay=0)
    url = "https://github.com/yaml/pyyaml/commit/5080ba513377b6355a0502104846ee804656f1e0"
    key = hashlib.sha1((url + ".patch").encode()).hexdigest()
    (tmp_path / f"{key}.patch").write_text(PATCH)
    monkeypatch.setattr("httpx.Client", lambda *a, **k: pytest.fail("network used"))
    assert f(url) == PATCH
    assert f("https://example.com/foo") is None
    (tmp_path / (hashlib.sha1(b"https://github.com/a/b/pull/1.patch").hexdigest() + ".patch")).write_text("")
    assert f("https://github.com/a/b/pull/1") is None      # cached miss


# --------------------------------------------------------------------------- #
# Tier 4 hook + reporting
# --------------------------------------------------------------------------- #

def test_llm_only_when_nothing_else():
    a = Advisory("X", summary="Something bad.", affected=[AffectedPackage("foo", "PyPI")])
    calls = []
    syms = extract_symbols(a, llm=lambda adv: calls.append(adv.id) or ["foo.bar"])
    assert calls == ["X"] and [(s.symbol, s.source) for s in syms] == [("foo.bar", "llm")]
    b = parse_osv({"id": "Y", "details": "`foo.dangerous()` is unsafe",
                   "affected": [{"package": {"name": "foo", "ecosystem": "PyPI"}}]})
    extract_symbols(b, llm=lambda adv: pytest.fail("llm should not run"))


def test_symbol_coverage(adv):
    advs = [copy.deepcopy(a) for a in adv.values()]
    for a in advs:
        extract_symbols(a)
    assert symbol_coverage(advs) == {"none": 1, "osv-imports": 1, "text-inferred": 1,
                                     "text-qualified": 1}
