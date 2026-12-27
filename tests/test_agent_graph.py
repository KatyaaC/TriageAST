"""Nodes, graph wiring and the repo-level engine. In-memory Qdrant, hashing
embedder, MockLLM and lexical reranker: fully offline and deterministic."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from agent.graph import build_graph
from agent.llm import MockLLM
from agent.models import DependencyAlert, Verdict
from agent.nodes import TriageContext, check_symbol
from agent.reranker import LexicalReranker
from agent.triage import TriageEngine, main as triage_main, render_text
from analyzer.call_graph import CallGraph
from analyzer.dependencies import link_imports, parse_dependencies
from ingestion.dedupe import dedupe
from ingestion.embedder import HashingEmbedder
from ingestion.indexer import AdvisoryIndex
from ingestion.osv_loader import parse_osv
from ingestion.pipeline import prepare
from ingestion.symbols import extract_symbols

FIX = Path(__file__).parent / "fixtures"


def build_index(advisories) -> AdvisoryIndex:
    idx = AdvisoryIndex(QdrantClient(":memory:"), "a", HashingEmbedder())
    idx.ensure_collection()
    idx.bulk_load(advisories)
    return idx


def osv(aid, pkg, fixed, *, introduced="0", imports=None, summary="", details=""):
    aff = {"package": {"name": pkg, "ecosystem": "PyPI"},
           "ranges": [{"type": "ECOSYSTEM", "events": [{"introduced": introduced}, {"fixed": fixed}]}]}
    if imports:
        aff["ecosystem_specific"] = {"imports": imports}
    return parse_osv({"id": aid, "summary": summary or f"bug in {pkg}", "details": details,
                      "affected": [aff]})


# --------------------------------------------------------------------------- #
# Verdict matrix on a synthetic repo
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def matrix(tmp_path_factory):
    repo = tmp_path_factory.mktemp("matrix")
    (repo / "requirements.txt").write_text("libx==1.0\nliby==1.0\n")
    (repo / "uv.lock").write_text('[[package]]\nname = "libt"\nversion = "1.0"\n')
    (repo / "app.py").write_text(textwrap.dedent("""
        import libx
        import liby

        def handler():
            libx.dangerous()
            liby.safe()

        def dead():
            liby.risky()

        if __name__ == "__main__":
            handler()
    """))
    advs, _ = dedupe([
        osv("PYSEC-1", "libx", "1.2", imports=[{"attribute": "dangerous", "modules": ["libx.core"]}]),
        osv("PYSEC-2", "libx", "1.1", imports=[{"attribute": "other", "modules": ["libx"]}]),
        osv("PYSEC-3", "liby", "1.1", imports=[{"attribute": "risky", "modules": ["liby"]}]),
        osv("PYSEC-4", "liby", "1.3", summary="memory corruption somewhere in liby"),
        osv("PYSEC-5", "libt", "1.5", summary="libt flaw"),
        osv("PYSEC-6", "libx", "0.9"),                                     # 1.0 not affected
        osv("PYSEC-7", "liby", "1.2", summary="Unsafe deserialization in liby",
            details="The GadgetFactory class and the parse_blob function are unsafe."),  # inferred only
    ])
    for a in advs:
        extract_symbols(a)
    idx = build_index(advs)
    report = TriageEngine(idx, MockLLM(), LexicalReranker()).analyze(repo)
    return repo, idx, report, {f.advisory_id: f for p in report.packages for f in p.findings}


@pytest.mark.parametrize("aid,verdict", [
    ("PYSEC-1", Verdict.REACHABLE),              # libx.core.dangerous ~ libx.dangerous (tail match)
    ("PYSEC-2", Verdict.NOT_CALLED),             # curated symbol, never called
    ("PYSEC-3", Verdict.PRESENT_UNREACHABLE),    # called only from dead()
    ("PYSEC-4", Verdict.POTENTIALLY_REACHABLE),  # no symbols; liby.safe is reachable
    ("PYSEC-5", Verdict.NEEDS_REVIEW),           # transitive, never imported
    ("PYSEC-7", Verdict.POTENTIALLY_REACHABLE),  # weak symbols may not suppress
])
def test_verdict_matrix(matrix, aid, verdict):
    assert matrix[3][aid].verdict is verdict, matrix[3][aid].reason


def test_version_gate_and_summary(matrix):
    _, _, report, findings = matrix
    assert "PYSEC-6" not in findings
    s = report.summary()
    assert s["raw_alerts"] == 6 and s["findings"] == 6
    assert (s["actionable"], s["suppressed"]) == (4, 2)
    assert s["suppression_rate_pct"] == pytest.approx(33.3)


def test_reachable_finding_has_trace_and_tail_match(matrix):
    f = matrix[3]["PYSEC-1"]
    chk = f.symbol_checks[0]
    assert (chk.symbol, chk.match, chk.matched_sinks) == ("libx.core.dangerous", "tail", ["libx.dangerous"])
    assert chk.path[0] == "app:<module>" and "libx.dangerous" in chk.path[-1]


def test_patches_and_priorities(matrix):
    _, _, report, _ = matrix
    by_pkg = {p.alert.package: p for p in report.packages}
    libx, liby, libt = by_pkg["libx"].patch, by_pkg["liby"].patch, by_pkg["libt"].patch
    assert (libx.priority, libx.target_version, libx.guardrail.passed) == ("urgent", "1.2", True)
    assert liby.priority == "review" and liby.target_version == "1.3"
    assert libt.target_version == "1.5" and "transitive" in " ".join(libt.notes)
    assert report.combined_diff.count("+++ b/requirements.txt") == 1
    for line in ("+libx==1.2", "+liby==1.3", "+libt>=1.5"):
        assert line in report.combined_diff


def test_threshold_lets_llm_symbols_suppress(matrix):
    repo, idx, _, _ = matrix

    class SymbolLLM(MockLLM):
        def extract_symbols(self, advisory, import_names):
            return ["liby.nothing_called"] if advisory["id"] == "PYSEC-4" else []

    strict = TriageEngine(idx, SymbolLLM(), LexicalReranker()).analyze(repo)
    loose = TriageEngine(idx, SymbolLLM(), LexicalReranker(), suppress_min_confidence=0.4).analyze(repo)
    get = lambda r: {f.advisory_id: f for p in r.packages for f in p.findings}["PYSEC-4"]
    assert get(strict).verdict is Verdict.POTENTIALLY_REACHABLE
    assert get(strict).symbol_checks[0].source == "llm"
    assert get(loose).verdict is Verdict.NOT_CALLED


def test_report_is_json_serialisable(matrix):
    d = json.loads(json.dumps(matrix[2].to_dict()))
    assert d["summary"]["verdicts"]["not_called"] == 1 and d["packages"][0]["trace"]
    assert "raw version-matched alerts: 6" in render_text(matrix[2])


# --------------------------------------------------------------------------- #
# Graph wiring
# --------------------------------------------------------------------------- #

def test_graph_skips_patch_when_nothing_affected(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    cg = CallGraph.build(tmp_path)
    deps = parse_dependencies(tmp_path)
    ctx = TriageContext(tmp_path, build_index([osv("PYSEC-9", "other", "1.0")]), MockLLM(),
                        LexicalReranker(), cg, deps, link_imports(deps, []))
    alert = DependencyAlert("zzz", "zzz", "1.0", "==1.0", "pinned", ["main"], [], [], [])
    out = build_graph(ctx).invoke({"alert": alert, "trace": []})
    assert out["findings"] == [] and "patch" not in out
    assert [t.split(":")[0] for t in out["trace"]] == ["rewrite[mock]", "retrieve", "verify"]


def test_check_symbol_exact_and_missing():
    cg = CallGraph.build(FIX / "vuln_app")
    assert check_symbol(cg, "requests.Session", "text-qualified", 0.8, None).match == "exact"
    assert check_symbol(cg, "jinja2", "x", 0.5, None).match == "prefix"
    miss = check_symbol(cg, "requests.utils.extract_zipped_paths", "text-qualified", 0.8, None)
    assert (miss.match, miss.present, miss.reachable) == ("none", False, False)


# --------------------------------------------------------------------------- #
# End to end on the bundled vulnerable app with real advisories
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def real_report():
    advs, _ = prepare([str(FIX / "agent_osv")])
    return TriageEngine(build_index(advs), MockLLM(), LexicalReranker()).analyze(FIX / "vuln_app")


def test_vuln_app_real_advisories(real_report):
    f = {f.advisory_id: f for p in real_report.packages for f in p.findings}
    assert f["CVE-2024-35195"].verdict is Verdict.REACHABLE           # requests.Session from a route
    assert f["CVE-2026-25645"].verdict is Verdict.NOT_CALLED          # extract_zipped_paths unused
    assert f["CVE-2020-14343"].verdict is Verdict.POTENTIALLY_REACHABLE
    assert "CVE-2020-1747" not in f                                    # fixed in the pinned 5.3.1
    assert real_report.summary()["raw_alerts"] == 13


def test_vuln_app_patch(real_report):
    p = {x.alert.package: x.patch for x in real_report.packages}
    assert {k: v.target_version for k, v in p.items()} == {
        "fastapi": "0.109.1", "jinja2": "3.1.6", "pyyaml": "5.4", "requests": "2.33.0"}
    assert all(v.guardrail.passed for v in p.values())
    assert any("major-version upgrade" in n for n in p["jinja2"].notes)
    assert "+PyYAML==5.4\n" in real_report.combined_diff
    req = p["requests"]
    assert req.priority == "urgent" and set(req.citations) >= {"CVE-2024-35195", "CVE-2026-25645"}


# --------------------------------------------------------------------------- #
# CLI against Qdrant local persistent mode (the Colab/Drive setup)
# --------------------------------------------------------------------------- #

def test_cli_with_persistent_local_qdrant(tmp_path, monkeypatch, capsys):
    from common import settings as s
    from ingestion.pipeline import run

    for k in ("QDRANT_URL", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "qdrant_db"))
    monkeypatch.setenv("CVEPATCHRAG_DATA_DIR", str(tmp_path / "data"))
    s.get_settings.cache_clear()
    try:
        rep = run([str(FIX / "agent_osv")], embedder=HashingEmbedder(),
                  checkpoint_path=tmp_path / "ck.json")
        assert rep["points_in_collection"] == rep["dedupe"]["groups"]
        s.close_qdrant_client()                         # simulate a new session reopening Drive
        assert triage_main([str(FIX / "vuln_app"), "--llm", "mock", "--reranker", "lexical",
                            "--embedder", "hashing", "--json"]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["summary"]["raw_alerts"] == 13 and out["llm"] == "mock"
    finally:
        s.close_qdrant_client()
        s.get_settings.cache_clear()


def test_llm_corroboration_upgrades_weak_symbols(matrix):
    repo, idx, _, _ = matrix

    class Corroborating(MockLLM):
        def extract_symbols(self, advisory, import_names):
            return ["liby.GadgetFactory", "liby.extra_api"] if advisory["id"] == "PYSEC-7" else []

    r = TriageEngine(idx, Corroborating(), LexicalReranker()).analyze(repo)
    f = {f.advisory_id: f for p in r.packages for f in p.findings}["PYSEC-7"]
    srcs = {c.symbol: (c.source, c.confidence) for c in f.symbol_checks}
    assert srcs["liby.GadgetFactory"] == ("text-inferred+llm", 0.8)   # agreed -> strong
    assert srcs["liby.parse_blob"] == ("text-inferred", 0.5)
    assert srcs["liby.extra_api"] == ("llm", 0.4)                 # LLM-only stays weak
    assert f.verdict is Verdict.NOT_CALLED                         # was POTENTIALLY_REACHABLE
