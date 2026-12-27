"""FastAPI service: endpoints, repo-source hardening, and the shared Qdrant client."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from agent.llm import MockLLM
from agent.reranker import LexicalReranker
from agent.triage import TriageEngine
from api.main import create_app
from api.repo_source import RepoSourceError, clone, validate_git_url, validate_ref
from ingestion.embedder import HashingEmbedder
from ingestion.indexer import AdvisoryIndex
from ingestion.pipeline import prepare

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def engine():
    advs, _ = prepare([str(FIX / "agent_osv")])
    idx = AdvisoryIndex(QdrantClient(":memory:"), "a", HashingEmbedder())
    idx.ensure_collection()
    idx.bulk_load(advs)
    return TriageEngine(idx, MockLLM(), LexicalReranker())


def fake_git(src: Path, calls: list):
    """Stands in for subprocess.run: 'clones' by copying a fixture."""
    def run(cmd, **kw):
        calls.append(cmd)
        if "clone" in cmd:
            shutil.copytree(src, cmd[-1])
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 0, "abc123\n", "")
    return run


@pytest.fixture
def client(engine):
    calls: list = []
    app = create_app(engine, allowed_roots=[FIX], git_runner=fake_git(FIX / "vuln_app", calls))
    with TestClient(app) as c:
        c.git_calls = calls
        yield c


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["points"] > 20 and r["llm"] == "mock"


def test_triage_local_path(client):
    r = client.post("/triage", json={"repo": str(FIX / "vuln_app")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["source"] == "path" and body["summary"]["raw_alerts"] == 13
    req = next(p for p in body["packages"] if p["package"] == "requests")
    reach = next(f for f in req["findings"] if f["advisory_id"] == "CVE-2024-35195")
    assert reach["verdict"] == "reachable"
    assert reach["evidence"][0]["call_path"][0] == "app.main:upload_config"
    assert req["patch"]["target_version"] == "2.33.0" and req["patch"]["guardrail"]["passed"]
    assert "+requests==2.33.0" in body["combined_diff"]


def test_triage_git_url_uses_hardened_clone(client):
    r = client.post("/triage", json={"repo": "https://github.com/example/vuln-app", "ref": "main"})
    assert r.status_code == 200, r.text
    assert r.json()["source"] == "git" and r.json()["commit"] == "abc123"
    cmd = client.git_calls[0]
    for flag in ("protocol.allow=never", "core.hooksPath=/dev/null", "--depth", "--single-branch"):
        assert flag in cmd
    assert cmd[cmd.index("--") + 1] == "https://github.com/example/vuln-app"
    assert cmd[cmd.index("--branch") + 1] == "main"


@pytest.mark.parametrize("repo,status", [
    ("/etc", 403),
    (str(FIX / ".." / ".." / "agent"), 403),            # traversal out of the allowed root
    (str(FIX / "does-not-exist"), 404),
    ("file:///etc/passwd", 400),
    ("http://github.com/a/b", 400),
    ("https://user:tok@github.com/a/b", 400),
    ("https://evil.example/a/b", 400),
    ("ext::sh -c touch% /tmp/pwned", 400),
    ("https://github.com/a/b?x=1", 400),
])
def test_repo_input_validation(client, repo, status):
    assert client.post("/triage", json={"repo": repo}).status_code == status


def test_ref_validation(client):
    bad = client.post("/triage", json={"repo": "https://github.com/a/b", "ref": "--upload-pack=x"})
    assert bad.status_code == 400
    assert client.post("/triage", json={"repo": str(FIX / "vuln_app"), "ref": "main"}).status_code == 400
    assert validate_ref("release/2.x") == "release/2.x"
    with pytest.raises(RepoSourceError):
        validate_ref("a/../b")


def test_clone_failure_and_timeout(tmp_path):
    fail = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 128, "", "fatal: not found")
    with pytest.raises(RepoSourceError) as e:
        clone("https://github.com/a/b", None, tmp_path / "x", runner=fail)
    assert e.value.status == 422 and "not found" in e.value.detail

    def slow(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 1)
    with pytest.raises(RepoSourceError) as e:
        clone("https://github.com/a/b", None, tmp_path / "y", runner=slow)
    assert e.value.status == 504
    assert validate_git_url("https://gitlab.com/group/proj.git")


def test_search_and_advisory(client):
    hits = client.post("/search", json={"query": "GHSA-8q59-q68h-6hv4", "k": 3}).json()
    assert hits[0]["match"] == "exact-id" and "pyyaml" in hits[0]["packages"]
    one = client.get("/advisories/PYSEC-2021-142").json()
    assert one["id"] == "CVE-2020-14343" and "5.4" in one["fixed_versions"]["pyyaml"]
    assert client.get("/advisories/CVE-1999-0001").status_code == 404
    assert client.post("/search", json={"query": ""}).status_code == 422


def test_empty_index_returns_503():
    idx = AdvisoryIndex(QdrantClient(":memory:"), "empty", HashingEmbedder())
    app = create_app(TriageEngine(idx, MockLLM(), LexicalReranker()), allowed_roots=[FIX])
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "empty-index"
        assert c.post("/triage", json={"repo": str(FIX / "vuln_app")}).status_code == 503


def test_app_shares_the_process_qdrant_client(tmp_path, monkeypatch):
    """Colab/Drive setup: ingestion in the notebook and the API in the same kernel
    must use ONE client; a second QdrantClient(path=...) would raise."""
    from common import settings as s
    from ingestion.pipeline import run

    for k in ("QDRANT_URL", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "qdrant_db"))
    monkeypatch.setenv("CVEPATCHRAG_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CVEPATCHRAG_EMBEDDER", "hashing")
    monkeypatch.setenv("CVEPATCHRAG_LLM", "mock")
    monkeypatch.setenv("CVEPATCHRAG_RERANKER", "lexical")
    s.get_settings.cache_clear()
    try:
        run([str(FIX / "agent_osv")], embedder=HashingEmbedder())       # notebook-side ingest
        with pytest.raises(RuntimeError, match="already accessed"):
            QdrantClient(path=str(tmp_path / "qdrant_db"))               # what a 2nd client hits
        app = create_app(allowed_roots=[FIX])                            # default engine
        with TestClient(app) as c:
            assert c.get("/health").json()["qdrant_mode"] == "path"
            assert c.post("/triage", json={"repo": str(FIX / "vuln_app")}).json()["summary"]["raw_alerts"] == 13
            assert app.state.get_engine().index.client is s.get_qdrant_client()
    finally:
        s.close_qdrant_client()
        s.get_settings.cache_clear()


def test_colab_serve_in_thread(engine):
    import httpx
    from api.colab import serve
    h = serve(create_app(engine, allowed_roots=[FIX]), port=8765)
    try:
        assert httpx.get(h.url + "/health", timeout=10).json()["status"] == "ok"
        assert h.public_url is None                      # not in Colab
    finally:
        h.stop()
    assert not h.thread.is_alive()
