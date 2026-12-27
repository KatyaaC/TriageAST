"""Unit tests for analyzer/dependencies.py and analyzer/import_map.py."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from analyzer.call_graph import CallGraph
from analyzer.dependencies import (TargetEnv, candidate_distributions, imports_for_distribution,
                                   link_imports, main, parse_dependencies, poetry_to_pep440,
                                   resolve_import)
from analyzer.import_map import namespace_candidates

FIXTURE = Path(__file__).parent / "fixtures" / "vuln_app"


def make_repo(tmp_path: Path, files: dict[str, str]) -> Path:
    for rel, src in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(src).lstrip())
    return tmp_path


# --------------------------------------------------------------------------- #
# Poetry constraint conversion
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("poetry,pep440", [
    ("^1.2.3", ">=1.2.3,<2.0.0"),
    ("^1.2", ">=1.2,<2.0"),
    ("^0.2.3", ">=0.2.3,<0.3.0"),
    ("^0.0.3", ">=0.0.3,<0.0.4"),
    ("^0", ">=0,<1"),
    ("~1.2.3", ">=1.2.3,<1.3"),
    ("~1.2", ">=1.2,<1.3"),
    ("~1", ">=1,<2"),
    ("~=1.4", "~=1.4"),
    ("1.2.3", "==1.2.3"),
    ("1.2.*", "==1.2.*"),
    ("*", ""),
    (">=1.2, <2.0", ">=1.2,<2.0"),
    (">=1.2 <2.0", ">=1.2,<2.0"),
    ("==2.31.0", "==2.31.0"),
])
def test_poetry_to_pep440(poetry, pep440):
    assert poetry_to_pep440(poetry) == pep440


def test_poetry_union_rejected():
    with pytest.raises(ValueError):
        poetry_to_pep440("^1.0 || ^2.0")


# --------------------------------------------------------------------------- #
# requirements.txt
# --------------------------------------------------------------------------- #

def test_requirements_full_syntax(tmp_path):
    repo = make_repo(tmp_path, {
        "requirements.txt": """
            # comment
            --index-url https://pypi.org/simple
            -r requirements/base.txt
            -c constraints.txt
            PyYAML==5.3.1 --hash=sha256:abc --hash=sha256:def
            requests[socks,security] >= 2.19, < 3   # inline comment
            pywin32==306; sys_platform == "win32"
            uvloop>=0.17 ; sys_platform != "win32"
            Django==3.2.0 \\
                --hash=sha256:111
            -e git+https://github.com/org/lib.git@v1.0#egg=internal-lib
            https://files.example.com/pkgs/Pillow-8.1.0-cp311-cp311-manylinux_2_17_x86_64.whl
            ./vendor/numpy-1.19.0.tar.gz
            -e .
            not a valid line !!
        """,
        "requirements/base.txt": "jinja2==2.10\n-r ../requirements.txt\n",
        "constraints.txt": "flask==1.0\nurllib3==1.24.1\n",
        "requirements-dev.txt": "pytest==7.0\nPyYAML==5.3.1\n",
    })
    r = parse_dependencies(repo)
    d = r.dependencies

    assert d["pyyaml"].pinned_version == "5.3.1" and d["pyyaml"].confidence == "pinned"
    assert d["pyyaml"].groups == {"main"}                   # main beats dev
    assert d["requests"].extras == ("security", "socks")
    assert d["requests"].specifier in ("<3,>=2.19", ">=2.19,<3")
    assert d["requests"].confidence == "range"
    assert d["requests"].could_be("2.25.0") and not d["requests"].could_be("3.1")
    assert d["pywin32"].marker_applies is False             # linux target
    assert d["uvloop"].marker_applies is True
    assert d["django"].pinned_version == "3.2.0"            # line continuation + hash
    assert d["internal-lib"].kind == "vcs" and d["internal-lib"].confidence == "unknown"
    assert d["pillow"].pinned_version == "8.1.0" and d["pillow"].kind == "url"
    assert d["numpy"].pinned_version == "1.19.0" and d["numpy"].kind == "path"
    assert d["jinja2"].pinned_version == "2.10"             # via -r, cycle back is harmless
    assert d["pytest"].groups == {"dev"}
    assert "flask" not in d                                 # constraints don't add deps
    assert any("unparseable" in w for w in r.warnings)


def test_constraints_fill_unversioned(tmp_path):
    repo = make_repo(tmp_path, {
        "requirements.txt": "-c c.txt\nurllib3\n",
        "c.txt": "urllib3==1.24.1\n",
    })
    assert parse_dependencies(repo).dependencies["urllib3"].pinned_version == "1.24.1"


def test_missing_include_warns(tmp_path):
    repo = make_repo(tmp_path, {"requirements.txt": "-r nope.txt\n"})
    assert any("not found" in w for w in parse_dependencies(repo).warnings)


def test_target_env_changes_marker_result(tmp_path):
    repo = make_repo(tmp_path, {"requirements.txt":
                                'importlib-metadata>=4; python_version < "3.8"\n'})
    assert not parse_dependencies(repo).dependencies["importlib-metadata"].marker_applies
    old = parse_dependencies(repo, TargetEnv(python_version="3.7"))
    assert old.dependencies["importlib-metadata"].marker_applies


# --------------------------------------------------------------------------- #
# pyproject.toml: PEP 621, PEP 735, Poetry
# --------------------------------------------------------------------------- #

def test_pep621_and_pep735(tmp_path):
    repo = make_repo(tmp_path, {"pyproject.toml": """
        [project]
        name = "demo"
        dependencies = ["fastapi>=0.100", "PyJWT==1.7.1", 'tomli; python_version < "3.11"']
        [project.optional-dependencies]
        yaml = ["PyYAML>=5"]
        [dependency-groups]
        test = ["pytest>=8", {include-group = "lint"}]
        lint = ["ruff"]
        typing = ["mypy", {include-group = "typing"}]
    """})
    r = parse_dependencies(repo)
    d = r.dependencies
    assert d["pyjwt"].pinned_version == "1.7.1"
    assert d["fastapi"].groups == {"main"}
    assert not d["tomli"].marker_applies
    assert d["pyyaml"].groups == {"extra:yaml"}
    assert d["ruff"].groups == {"dev"}       # pulled in via include-group
    assert any("cyclic" in w for w in r.warnings)
    assert {x.name for x in r.runtime()} == {"fastapi", "pyjwt"}


def test_poetry_tables(tmp_path):
    repo = make_repo(tmp_path, {"pyproject.toml": """
        [tool.poetry]
        name = "demo"
        [tool.poetry.dependencies]
        python = "^3.9"
        requests = "^2.19"
        Pillow = {version = "~8.1", extras = ["tiff"]}
        lxml = {version = "4.6.2", optional = true}
        mylib = {git = "https://github.com/org/mylib.git", tag = "v2"}
        numpy = [
            {version = "^1.19", python = "<3.10"},
            {version = "^1.26", python = ">=3.10"},
        ]
        pywin32 = {version = "*", markers = "sys_platform == 'win32'"}
        [tool.poetry.dev-dependencies]
        black = "22.1.0"
        [tool.poetry.group.docs.dependencies]
        sphinx = "^7"
        [tool.poetry.group.test.dependencies]
        pytest = "^8"
    """})
    d = parse_dependencies(repo).dependencies
    assert "python" not in d
    assert d["requests"].specifier == ">=2.19,<3.0"
    assert d["pillow"].specifier == ">=8.1,<8.2" and d["pillow"].extras == ("tiff",)
    assert d["lxml"].pinned_version == "4.6.2" and d["lxml"].groups == {"extra:lxml"}
    assert d["mylib"].kind == "vcs" and d["mylib"].url.endswith("@v2")
    assert d["numpy"].specifier == ">=1.26,<2.0"          # target 3.11 picks second branch
    assert not d["pywin32"].marker_applies
    assert d["black"].groups == {"dev"}
    assert d["sphinx"].groups == {"docs"}
    assert d["pytest"].groups == {"dev"}


def test_setup_cfg_and_pipfile(tmp_path):
    repo = make_repo(tmp_path, {
        "setup.cfg": """
            [options]
            install_requires =
                urllib3==1.24.1
                certifi
            [options.extras_require]
            s3 = boto3>=1.20
        """,
        "Pipfile": """
            [packages]
            flask = "==1.0"
            werkzeug = "*"
            [dev-packages]
            pytest = {version = ">=7"}
        """,
    })
    d = parse_dependencies(repo).dependencies
    assert d["urllib3"].pinned_version == "1.24.1"
    assert d["boto3"].groups == {"extra:s3"}
    assert d["flask"].pinned_version == "1.0"
    assert d["werkzeug"].specifier == ""
    assert d["pytest"].groups == {"dev"}


def test_invalid_toml_is_a_warning_not_a_crash(tmp_path):
    repo = make_repo(tmp_path, {"pyproject.toml": "[project\nbroken"})
    assert any("invalid TOML" in w for w in parse_dependencies(repo).warnings)


# --------------------------------------------------------------------------- #
# Lockfiles
# --------------------------------------------------------------------------- #

def test_poetry_lock_refines_and_adds_transitives(tmp_path):
    repo = make_repo(tmp_path, {
        "pyproject.toml": '[tool.poetry.dependencies]\nrequests = "^2.19"\n',
        "poetry.lock": """
            [[package]]
            name = "requests"
            version = "2.19.1"
            [[package]]
            name = "urllib3"
            version = "1.23"
            [[package]]
            name = "pytest"
            version = "7.0.0"
            category = "dev"
        """,
    })
    d = parse_dependencies(repo).dependencies
    assert d["requests"].locked_version == "2.19.1" and d["requests"].confidence == "locked"
    assert d["urllib3"].groups == {"transitive"} and d["urllib3"].resolved_version == "1.23"
    assert d["pytest"].groups == {"dev"}


def test_uv_lock_skips_project_itself(tmp_path):
    repo = make_repo(tmp_path, {"uv.lock": """
        version = 1
        [[package]]
        name = "demo"
        version = "0.1.0"
        source = { editable = "." }
        [[package]]
        name = "jinja2"
        version = "2.10.1"
        source = { registry = "https://pypi.org/simple" }
    """})
    r = parse_dependencies(repo)
    assert "demo" not in r.dependencies
    assert r.dependencies["jinja2"].locked_version == "2.10.1"
    assert r.lockfiles == ["uv.lock"]


def test_pipfile_lock(tmp_path):
    repo = make_repo(tmp_path, {"Pipfile.lock": json.dumps({
        "default": {"django": {"version": "==3.2.0"}},
        "develop": {"pytest": {"version": "==7.0.0"}},
    })})
    d = parse_dependencies(repo).dependencies
    assert d["django"].locked_version == "3.2.0" and d["pytest"].groups == {"dev"}


def test_conflicting_locks_warn(tmp_path):
    repo = make_repo(tmp_path, {
        "poetry.lock": '[[package]]\nname = "x"\nversion = "1.0"\n',
        "svc/uv.lock": '[[package]]\nname = "x"\nversion = "2.0"\n',
    })
    assert any("conflicting locked versions" in w for w in parse_dependencies(repo).warnings)


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #

def test_discovery_depth_and_exclusions(tmp_path):
    repo = make_repo(tmp_path, {
        "backend/requirements.txt": "flask==1.0\n",
        ".venv/lib/requirements.txt": "evil==1\n",
        "docs/requirements.txt": "sphinx==1\n",
        "a/b/c/d/e/requirements.txt": "toodeep==1\n",
        "requirements.in": "loose\n",
        "requirements.txt": "loose==1.0\n",     # pip-compile output wins over .in
    })
    r = parse_dependencies(repo)
    assert set(r.dependencies) == {"flask", "loose"}
    assert r.dependencies["loose"].pinned_version == "1.0"
    assert "requirements.in" not in r.manifests


def test_not_a_directory(tmp_path):
    with pytest.raises(NotADirectoryError):
        parse_dependencies(tmp_path / "nope")


# --------------------------------------------------------------------------- #
# Import -> distribution mapping
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("module,expected", [
    ("yaml", "pyyaml"),
    ("jwt", "pyjwt"),
    ("cv2", "opencv-python"),
    ("PIL", "pillow"),
    ("sklearn", "scikit-learn"),
    ("bs4", "beautifulsoup4"),
    ("Crypto", "pycryptodome"),
    ("google.protobuf", "protobuf"),
    ("google.cloud.storage", "google-cloud-storage"),
    ("azure.storage.blob", "azure-storage-blob"),
    ("ruamel.yaml", "ruamel-yaml"),
])
def test_curated_mapping_undeclared(module, expected):
    r = resolve_import(module, declared=(), use_env=False)
    assert r.distribution == expected and not r.declared


def test_declared_dist_wins_over_curated_default():
    r = resolve_import("cv2", declared=["opencv-python-headless"], use_env=False)
    assert r.distribution == "opencv-python-headless" and r.declared
    r = resolve_import("jwt", declared=["python-jwt"], use_env=False)
    assert r.distribution == "python-jwt"


def test_identity_prefix_variants():
    assert resolve_import("magic", ["python-magic"], use_env=False).distribution == "python-magic"
    assert resolve_import("requests", ["Requests"], use_env=False).distribution == "requests"
    r = resolve_import("somethingobscure", [], use_env=False)
    assert r.distribution == "somethingobscure" and r.method == "identity" and not r.declared


def test_namespace_rules():
    assert namespace_candidates("google.cloud.bigquery") == ["google-cloud-bigquery"]
    assert namespace_candidates("azure.storage.blob")[0] == "azure-storage-blob"
    assert namespace_candidates("yaml") == []


def test_candidates_are_unique_and_ordered():
    names = [d for d, _ in candidate_distributions("cv2", use_env=False)]
    assert names[0] == "opencv-python" and len(names) == len(set(names))


def test_reverse_mapping():
    assert "yaml" in imports_for_distribution("PyYAML")
    assert "cv2" in imports_for_distribution("opencv-python-headless")
    assert imports_for_distribution("totally-unknown-pkg") == {"totally_unknown_pkg"}


def test_link_imports_end_to_end(tmp_path):
    repo = make_repo(tmp_path, {
        "requirements.txt": "PyYAML==5.3.1\nopencv-python-headless==4.5.1.48\nuvicorn==0.20\n",
        "app.py": """
            import yaml, cv2
            from PIL import Image
            from google.cloud import storage
            if __name__ == "__main__":
                yaml.load("x"); cv2.imread("a"); Image.open("b"); storage.Client()
        """,
    })
    rep = parse_dependencies(repo)
    link = link_imports(rep, CallGraph.build(repo).third_party_imports, use_env=False)
    assert link.distribution_of("yaml") == "pyyaml"
    assert link.distribution_of("cv2") == "opencv-python-headless"
    assert link.resolutions["google.cloud.storage"].distribution == "google-cloud-storage"
    assert link.undeclared == ["PIL", "google.cloud.storage"]
    assert link.unused == ["uvicorn"]


def test_link_accepts_plain_strings():
    from analyzer.dependencies import DependencyReport
    rep = DependencyReport(".", {}, [], [], [], TargetEnv())
    link = link_imports(rep, ["yaml.constructor", "yaml"], use_env=False)
    assert list(link.resolutions) == ["yaml"]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def test_cli_json_with_link(capsys):
    assert main([str(FIXTURE), "--link", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dependencies"]["pyyaml"]["confidence"] == "pinned"
    assert out["imports"]["yaml"]["distribution"] == "pyyaml"
    assert out["undeclared_imports"] == []


def test_cli_text(capsys):
    assert main([str(FIXTURE), "--link"]) == 0
    assert "PyYAML" in capsys.readouterr().out
