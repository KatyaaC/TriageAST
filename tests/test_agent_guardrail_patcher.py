"""Guardrail (no hallucinated versions or citations) and manifest patching."""

from __future__ import annotations

import textwrap

import pytest

from agent.guardrail import GuardrailContext, allowed_targets, check_remediation
from agent.llm import RemediationOut
from agent.patcher import (bump_requirement_line, plan_upgrade, rewrite_specifier, unified_diff)
from analyzer.dependencies import parse_dependencies


def payload(aid, *ranges, versions=(), package="pkg"):
    return {"id": aid, "affected": [{"package": package, "ecosystem": "PyPI",
                                     "ranges": [{"type": "ECOSYSTEM", "events": list(r)} for r in ranges],
                                     "versions": list(versions)}]}


FINDINGS = [{"advisory_id": "CVE-2020-14343", "verdict": "reachable", "reason": "r"}]


def gctx(allowed=("5.4",), current="5.3.1"):
    return GuardrailContext("PyYAML", current, list(allowed),
                            {"CVE-2020-14343", "GHSA-8q59-q68h-6hv4", "PYSEC-2021-142"},
                            {"5.1", "5.3.1", "5.4"}, {"9.8"})


# --------------------------------------------------------------------------- #
# allowed_targets
# --------------------------------------------------------------------------- #

def test_allowed_targets_skips_fixes_hit_by_other_advisories():
    a = payload("A", [{"introduced": "0"}, {"fixed": "1.5"}])
    b = payload("B", [{"introduced": "1.5"}, {"fixed": "2.0"}])      # regression in 1.5
    plan = allowed_targets("1.0", [a, b], "pkg")
    assert plan.allowed == ["2.0"] and plan.fixable == ["A", "B"] and plan.unfixed == []


def test_allowed_targets_unfixed_and_current_filter():
    a = payload("A", [{"introduced": "0"}, {"fixed": "1.5"}])
    u = payload("U", [{"introduced": "0"}, {"last_affected": "3.0"}])
    plan = allowed_targets("1.6", [a, u], "pkg")
    assert plan.allowed == [] and plan.unfixed == ["U"]               # 1.5 < installed 1.6
    assert allowed_targets(None, [a], "pkg").allowed == ["1.5"]       # range-only dep


# --------------------------------------------------------------------------- #
# check_remediation
# --------------------------------------------------------------------------- #

def test_clean_llm_output_passes():
    rem = RemediationOut(target_version="5.4", citations=["CVE-2020-14343"],
                         rationale="Upgrade PyYAML 5.3.1 to 5.4 to fix [CVE-2020-14343] (CVSS 9.8) "
                                   "on Python 3.8+.")
    target, text, cites, rep = check_remediation(rem, gctx(), FINDINGS)
    assert (target, rep.passed, rep.rationale_source, rep.llm_version_accepted) == ("5.4", True, "llm", True)
    assert text == rem.rationale and cites == ["CVE-2020-14343"]


@pytest.mark.parametrize("rem,expect", [
    (RemediationOut(target_version="5.4.2", rationale="Use 5.4.2 [CVE-2020-14343]",
                    citations=["CVE-2020-14343"]), "not in allowed"),
    (RemediationOut(target_version="v5.4", rationale="Fixed [CVE-2099-0001].", citations=[]),
     "not retrieved"),
    (RemediationOut(target_version="5.4", rationale="Just upgrade.", citations=[]), "cites no advisory"),
    (RemediationOut(target_version="5.4", rationale="[CVE-2020-14343] was fixed in 5.3.2.",
                    citations=["CVE-2020-14343"]), "ungrounded version '5.3.2'"),
])
def test_violations_fall_back_to_safe_template(rem, expect):
    target, text, cites, rep = check_remediation(rem, gctx(), FINDINGS)
    assert not rep.passed and any(expect in v for v in rep.violations)
    assert target == "5.4" and rep.rationale_source == "template"
    assert "[CVE-2020-14343]" in text and "5.4" in text and cites == ["CVE-2020-14343"]
    # the template itself must always satisfy the guardrail
    again = check_remediation(RemediationOut(target_version=target, rationale=text, citations=cites),
                              gctx(), FINDINGS)[3]
    assert again.passed


def test_v_prefix_and_alias_citations_accepted():
    rem = RemediationOut(target_version="v5.4", citations=["ghsa-8q59-q68h-6hv4"],
                         rationale="Upgrade to 5.4 ([PYSEC-2021-142]).")
    assert check_remediation(rem, gctx(), FINDINGS)[3].passed


def test_no_fix_available():
    ok = RemediationOut(target_version=None, rationale="No fix for [CVE-2020-14343] yet.",
                        citations=["CVE-2020-14343"])
    t, _, _, rep = check_remediation(ok, gctx(allowed=()), FINDINGS)
    assert t is None and rep.passed
    bad = RemediationOut(target_version="6.0", rationale="Upgrade [CVE-2020-14343].",
                         citations=["CVE-2020-14343"])
    t, text, _, rep = check_remediation(bad, gctx(allowed=()), FINDINGS)
    assert t is None and not rep.passed and "No released version" in text


# --------------------------------------------------------------------------- #
# Specifier + line rewriting
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("old,new", [
    ("==2.19.0", "==2.31.0"), ("", ">=2.31.0"), (">=2.0", ">=2.31.0"),
    (">=2.0,<3", ">=2.31.0,<3"), (">=2.0,<2.30", ">=2.31.0"), ("~=2.19", ">=2.31.0,~=2.19"),
    ("==2.*", ">=2.31.0"), ("!=2.31.0,>=2", ">=2.31.0"),
])
def test_rewrite_specifier(old, new):
    assert rewrite_specifier(old, "2.31.0")[0] == new


def test_bump_line_preserves_extras_marker_comment_and_drops_hashes():
    line = 'requests[socks]==2.19.0 ; python_version >= "3.8" --hash=sha256:aa  # http client'
    out, notes = bump_requirement_line(line, "requests", "2.31.0")
    assert out == 'requests[socks]==2.31.0; python_version >= "3.8"  # http client'
    assert any("hash" in n for n in notes)
    assert bump_requirement_line("flask==1.0", "requests", "2.31.0") == (None, [])
    out, notes = bump_requirement_line("requests @ git+https://github.com/psf/requests@v2.19.0",
                                       "requests", "2.31.0")
    assert out is None and "manually" in notes[0]


# --------------------------------------------------------------------------- #
# Whole-manifest planning
# --------------------------------------------------------------------------- #

def mk(tmp_path, files):
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(text).lstrip())
    return tmp_path


def test_requirements_with_continuation_lines(tmp_path):
    repo = mk(tmp_path, {"requirements.txt": """
        flask==2.0
        PyYAML==5.3.1 \\
            --hash=sha256:aaa \\
            --hash=sha256:bbb
        requests>=2.0
    """})
    deps = parse_dependencies(repo)
    res = plan_upgrade(repo, {}, deps.get("pyyaml"), "pyyaml", "PyYAML", "5.4", ["CVE-1"])
    assert res.files["requirements.txt"] == "flask==2.0\nPyYAML==5.4\nrequests>=2.0\n"
    diff = unified_diff({"requirements.txt": (repo / "requirements.txt").read_text()}, res.files)
    assert diff.startswith("--- a/requirements.txt\n+++ b/requirements.txt") and "+PyYAML==5.4" in diff


def test_pyproject_pep621_and_poetry(tmp_path):
    repo = mk(tmp_path, {"pyproject.toml": """
        [project]
        dependencies = ["Jinja2>=2.10", 'requests==2.19.0']
        [project.optional-dependencies]
        tpl = ["jinja2[i18n]>=2.0,<3.2"]
        [tool.poetry.dependencies]
        python = "^3.9"
        jinja2 = "^2.10"
        "PyYAML" = {version = "5.3.1", extras = ["libyaml"]}
        mylib = {git = "https://github.com/x/mylib.git"}
    """, "poetry.lock": ""})
    deps = parse_dependencies(repo)
    j = plan_upgrade(repo, {}, deps.get("jinja2"), "jinja2", "Jinja2", "3.1.6", ["C"], deps.lockfiles)
    text = j.files["pyproject.toml"]
    assert '"Jinja2>=3.1.6"' in text and '"jinja2[i18n]>=3.1.6,<3.2"' in text and 'jinja2 = "^3.1.6"' in text
    assert any("regenerate poetry.lock" in n for n in j.notes)
    y = plan_upgrade(repo, {"pyproject.toml": text}, deps.get("pyyaml"), "pyyaml", "PyYAML", "5.4", ["C"])
    assert '"PyYAML" = {version = "5.4", extras = ["libyaml"]}' in y.files["pyproject.toml"]
    assert '"Jinja2>=3.1.6"' in y.files["pyproject.toml"]          # cumulative working copy
    m = plan_upgrade(repo, {}, deps.get("mylib"), "mylib", "mylib", "2.0", ["C"])
    assert m.manual and any("manually" in n for n in m.notes)


def test_setup_cfg_and_pipfile(tmp_path):
    repo = mk(tmp_path, {
        "setup.cfg": "[options]\ninstall_requires =\n    urllib3==1.24.1\n    certifi\n",
        "Pipfile": '[packages]\nflask = "==1.0"\n',
    })
    deps = parse_dependencies(repo)
    u = plan_upgrade(repo, {}, deps.get("urllib3"), "urllib3", "urllib3", "1.26.5", ["C"])
    assert "    urllib3==1.26.5\n" in u.files["setup.cfg"]
    f = plan_upgrade(repo, {}, deps.get("flask"), "flask", "flask", "2.2.5", ["C"])
    assert 'flask = "==2.2.5"' in f.files["Pipfile"]


def test_transitive_dependency_gets_constraint_line(tmp_path):
    repo = mk(tmp_path, {"requirements.txt": "requests==2.31.0", "uv.lock": """
        [[package]]
        name = "urllib3"
        version = "1.26.4"
    """})
    deps = parse_dependencies(repo)
    res = plan_upgrade(repo, {}, deps.get("urllib3"), "urllib3", "urllib3", "1.26.5", ["CVE-2021-33503"])
    assert res.files["requirements.txt"] == ("requests==2.31.0\nurllib3>=1.26.5  # security pin for "
                                             "transitive dependency: CVE-2021-33503\n")
    bare = mk(tmp_path / "bare", {"uv.lock": '[[package]]\nname = "x"\nversion = "1"\n'})
    d2 = parse_dependencies(bare)
    r2 = plan_upgrade(bare, {}, d2.get("x"), "x", "x", "2", ["C"])
    assert r2.manual and not r2.files
