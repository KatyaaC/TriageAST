"""Unit tests for analyzer/call_graph.py.

Two kinds of tests:
  * the checked-in vuln_app fixture (end-to-end, realistic layout)
  * tiny inline repos built in tmp_path, one resolution rule each
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from analyzer.call_graph import CallGraph, EdgeKind, dotted_parts, main, PY_LANGUAGE
from tree_sitter import Parser

FIXTURE = Path(__file__).parent / "fixtures" / "vuln_app"


def make_repo(tmp_path: Path, files: dict[str, str]) -> Path:
    for rel, src in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(src).lstrip())
    return tmp_path


def hop_targets(result) -> list[str]:
    return [h.callee for h in result.paths[0].hops]


# --------------------------------------------------------------------------- #
# End-to-end on the fixture
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def cg() -> CallGraph:
    return CallGraph.build(FIXTURE)


class TestFixtureRepo:
    def test_detects_route_and_main_guard_entries(self, cg):
        assert {"app.main:upload_config", "app.main:health",
                "app.main:<module>", "scripts.render:<module>"} <= cg.detected_entries

    def test_third_party_inventory_excludes_stdlib_and_local(self, cg):
        assert cg.third_party_packages() == {"fastapi", "yaml", "requests", "jinja2"}
        assert "pickle.loads" not in cg.external_symbols("third_party")
        assert "pickle.loads" in cg.external_symbols("stdlib")

    def test_yaml_load_reachable_through_alias_reexport_and_self(self, cg):
        r = cg.reachability("yaml.load")
        assert r.reachable and r.present
        assert r.paths[0].entry == "app.main:upload_config"
        assert hop_targets(r) == [
            "app.services:ConfigService.parse",
            "app.services:ConfigService._load",
            "ext:yaml.load",
        ]
        assert r.paths[0].confidence == "high"

    def test_trace_has_call_site_locations(self, cg):
        hop = cg.reachability("yaml.load").paths[0].hops[-1]
        assert (hop.file, hop.line) == ("app/services.py", 15)

    def test_pickle_loads_present_but_unreachable(self, cg):
        r = cg.reachability("pickle.loads")
        assert r.present and not r.reachable
        assert [(s.file, s.line) for s in r.call_sites] == [("app/legacy.py", 6)]

    def test_constructor_edge(self, cg):
        r = cg.reachability("requests.Session")
        assert r.reachable
        assert r.paths[0].hops[0].kind == EdgeKind.CONSTRUCTOR.value

    def test_symbol_not_called(self, cg):
        r = cg.reachability("subprocess.Popen")
        assert not r.present and not r.reachable and r.paths == []

    def test_prefix_query_matches_on_dotted_boundary(self, cg):
        assert cg.sinks_for("jinja2") == ["ext:jinja2.Template", "ext:jinja2.Template.render"]
        assert cg.sinks_for("jinja") == []

    def test_explicit_entry_override(self, cg):
        # From /health alone, yaml.load is not reachable
        assert not cg.reachability("yaml.load", entries=["health"]).reachable
        assert cg.reachability("yaml.load", entries=["app.main:upload_config"]).reachable

    def test_unknown_entry_raises(self, cg):
        with pytest.raises(ValueError):
            cg.reachability("yaml.load", entries=["does_not_exist"])


# --------------------------------------------------------------------------- #
# Resolution rules, one per test
# --------------------------------------------------------------------------- #

def test_import_alias(tmp_path):
    repo = make_repo(tmp_path, {"m.py": """
        import yaml as y
        def run(): y.load("x")
        if __name__ == '__main__': run()
    """})
    assert CallGraph.build(repo).reachability("yaml.load").reachable


def test_from_import_alias_and_submodule_import(tmp_path):
    repo = make_repo(tmp_path, {"m.py": """
        from xml.etree import ElementTree as ET
        import lxml.etree
        def a(): ET.fromstring("<x/>")
        def b(): lxml.etree.parse("f")
        if "__main__" == __name__:
            a(); b()
    """})
    cg = CallGraph.build(repo)
    assert cg.reachability("xml.etree.ElementTree.fromstring").reachable
    assert cg.reachability("lxml.etree.parse").reachable


def test_relative_imports_multiple_levels(tmp_path):
    repo = make_repo(tmp_path, {
        "pkg/__init__.py": "",
        "pkg/sub/__init__.py": "",
        "pkg/util.py": "import pickle\ndef sink(b): return pickle.loads(b)\n",
        "pkg/sub/mod.py": """
            from ..util import sink
            from .. import util
            def one(): sink(b"")
            def two(): util.sink(b"")
        """,
    })
    cg = CallGraph.build(repo)
    for entry in ("pkg.sub.mod:one", "pkg.sub.mod:two"):
        assert cg.reachability("pickle.loads", entries=[entry]).reachable, entry


def test_star_import(tmp_path):
    repo = make_repo(tmp_path, {"m.py": """
        from yaml import *
        def go(): load("x")
        if __name__ == "__main__": go()
    """})
    assert CallGraph.build(repo).reachability("yaml.load").reachable


def test_local_instance_alias(tmp_path):
    repo = make_repo(tmp_path, {"m.py": """
        import pickle
        def go(f):
            u = pickle.Unpickler(f)
            return u.load()
        if __name__ == "__main__": go(None)
    """})
    assert CallGraph.build(repo).reachability("pickle.Unpickler.load").reachable


def test_function_alias_and_module_global_defined_later(tmp_path):
    repo = make_repo(tmp_path, {"m.py": """
        import yaml
        def go():
            return client.get("u"), loader("x")
        import requests
        client = requests.Session()
        loader = yaml.load
        if __name__ == "__main__": go()
    """})
    cg = CallGraph.build(repo)
    assert cg.reachability("requests.Session.get").reachable
    assert cg.reachability("yaml.load").reachable


def test_callbacks_are_reference_edges(tmp_path):
    repo = make_repo(tmp_path, {"m.py": """
        import pickle, threading
        from concurrent.futures import ThreadPoolExecutor
        def worker(): pickle.loads(b"")
        def a(): threading.Thread(target=worker).start()
        def b(): ThreadPoolExecutor().submit(pickle.loads, b"")
    """})
    cg = CallGraph.build(repo)
    ra = cg.reachability("pickle.loads", entries=["a"])
    assert ra.reachable and ra.paths[0].confidence == "heuristic"
    assert ra.paths[0].hops[0].kind == EdgeKind.REFERENCE.value
    assert cg.reachability("pickle.loads", entries=["b"]).reachable


def test_name_match_fallback_and_toggle(tmp_path):
    repo = make_repo(tmp_path, {"m.py": """
        import subprocess
        class Runner:
            def execute(self, cmd): subprocess.call(cmd, shell=True)
        def handler(obj): obj.execute("ls")
    """})
    r = CallGraph.build(repo).reachability("subprocess.call", entries=["handler"])
    assert r.reachable and r.paths[0].confidence == "heuristic"
    r2 = CallGraph.build(repo, name_match=False).reachability("subprocess.call", entries=["handler"])
    assert not r2.reachable


def test_certain_path_preferred_over_heuristic(tmp_path):
    repo = make_repo(tmp_path, {"m.py": """
        import os
        class A:
            def run(self): self.step()
            def step(self): os.system("x")
        def entry(a):
            a.step()       # unknown receiver: 2-hop NAME_MATCH path
            helper()       # 3-hop path, every edge certain
        def helper(): A.step(None)
    """})
    cg = CallGraph.build(repo)
    assert cg.graph.edges["m:entry", "m:A.step"]["kind"] == EdgeKind.NAME_MATCH.value
    r = cg.reachability("os.system", entries=["entry"])
    assert r.paths[0].confidence == "high"
    assert [h.callee for h in r.paths[0].hops] == ["m:helper", "m:A.step", "ext:os.system"]


def test_nested_functions(tmp_path):
    repo = make_repo(tmp_path, {"m.py": """
        import marshal
        def outer():
            def inner(): marshal.loads(b"")
            return inner()
    """})
    r = CallGraph.build(repo).reachability("marshal.loads", entries=["outer"])
    assert r.reachable and r.paths[0].confidence == "high"


def test_package_root_alias_for_monorepo(tmp_path):
    # Code lives in backend/, imports as `app.*` because backend/ is on sys.path
    repo = make_repo(tmp_path, {
        "backend/app/__init__.py": "",
        "backend/app/db.py": "import pickle\ndef load(b): return pickle.loads(b)\n",
        "backend/app/api.py": """
            from app.db import load
            from flask import Flask
            app = Flask(__name__)
            @app.route("/x")
            def view(): return load(b"")
        """,
    })
    cg = CallGraph.build(repo)
    assert "app" not in cg.third_party_packages()
    assert cg.reachability("pickle.loads").reachable


def test_src_layout(tmp_path):
    repo = make_repo(tmp_path, {
        "src/lib/__init__.py": "",
        "src/lib/core.py": "import yaml\ndef f(): yaml.load('x')\n",
        "src/lib/cli.py": "from lib.core import f\nif __name__ == '__main__': f()\n",
    })
    assert CallGraph.build(repo).reachability("yaml.load").reachable


def test_class_based_entry_decorators(tmp_path):
    repo = make_repo(tmp_path, {"tasks.py": """
        from celery import shared_task
        import yaml
        @shared_task
        def job(): yaml.load("x")
    """})
    cg = CallGraph.build(repo)
    assert "tasks:job" in cg.detected_entries
    assert cg.reachability("yaml.load").reachable


def test_no_entries_falls_back_to_module_level(tmp_path):
    repo = make_repo(tmp_path, {"lib.py": "import yaml\nCFG = yaml.load('a: 1')\n"})
    r = CallGraph.build(repo).reachability("yaml.load")
    assert r.entry_fallback and r.reachable


def test_tests_and_venv_excluded_by_default(tmp_path):
    repo = make_repo(tmp_path, {
        "app.py": "x = 1\n",
        "tests/test_app.py": "import yaml\nyaml.load('x')\n",
        ".venv/lib/site.py": "import pickle\npickle.loads(b'')\n",
    })
    cg = CallGraph.build(repo)
    assert cg.external_symbols(origin=None) == set()
    assert "yaml.load" in CallGraph.build(repo, include_tests=True).external_symbols()


def test_syntax_errors_are_tolerated(tmp_path):
    repo = make_repo(tmp_path, {
        "bad.py": "def broken(:\n    pass\n",
        "good.py": "import yaml\nif __name__ == '__main__': yaml.load('x')\n",
    })
    cg = CallGraph.build(repo)
    assert cg.stats["files_with_syntax_errors"] == 1
    assert cg.reachability("yaml.load").reachable


def test_deep_expression_does_not_recurse(tmp_path):
    expr = " + ".join(["1"] * 5000)
    repo = make_repo(tmp_path, {"gen.py": f"x = {expr}\n"})
    CallGraph.build(repo)  # must not raise RecursionError


def test_builtins_counted_not_unresolved(tmp_path):
    repo = make_repo(tmp_path, {"m.py": "print(len([1]))\n"})
    stats = CallGraph.build(repo).stats
    assert stats["calls_builtin"] == 2 and stats.get("calls_unresolved", 0) == 0


# --------------------------------------------------------------------------- #
# Helpers + CLI
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("src,expected", [
    ("a.b.c()", ["a", "b", "c"]),
    ("requests.Session().get()", ["requests", "Session", "get"]),
    ("(yaml).load()", ["yaml", "load"]),
    ("'x'.join([])", None),
    ("d['k']()", None),
])
def test_dotted_parts(src, expected):
    tree = Parser(PY_LANGUAGE).parse(src.encode())
    call = tree.root_node.named_children[0].named_children[0]
    assert dotted_parts(call.child_by_field_name("function")) == expected


def test_cli_json(capsys):
    assert main([str(FIXTURE), "-s", "yaml.load", "-s", "pickle.loads", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    verdicts = {r["symbol"]: r["reachable"] for r in out["reachability"]}
    assert verdicts == {"yaml.load": True, "pickle.loads": False}
    assert "yaml" in out["summary"]["third_party_packages"]
