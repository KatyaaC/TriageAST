"""
api/main.py — FastAPI service.

    POST /triage           repo path or https Git URL → reachable vs unreachable CVEs,
                           call-path traces, guardrailed patch diff with citations
    POST /search           hybrid search over the advisory index
    GET  /advisories/{id}  one advisory by CVE / GHSA / PYSEC id
    GET  /health

Qdrant: the app NEVER opens its own client. It goes through
common.settings.get_qdrant_client(), so when the server runs inside the Colab
kernel (api/colab.py) it shares the notebook's Drive-backed client, with no
folder-lock conflict. All index access is serialised with one lock, because
Qdrant's local mode is an in-process store that is not safe for concurrent
writers, and triage is CPU-bound anyway.

    uvicorn api.main:app            # outside Colab
    from api.colab import serve     # inside Colab (same process, same client)
"""

from __future__ import annotations

import logging
import os
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException

from agent.models import jsonable
from agent.triage import RepoReport, TriageEngine
from api.repo_source import (DEFAULT_GIT_HOSTS, RepoSourceError, clone, is_git_url,
                             resolve_local)
from api.schemas import (FindingOut, GuardrailOut, Health, PackageOut, PatchOut, SearchHit,
                         SearchRequest, Summary, SymbolEvidence, TriageRequest, TriageResponse)

log = logging.getLogger("api")


def default_roots() -> list[Path]:
    env = os.environ.get("CVEPATCHRAG_REPO_ROOTS")
    if env:
        return [Path(p) for p in env.split(os.pathsep) if p]
    from common.settings import in_colab
    return [Path("/content")] if in_colab() else [Path.cwd()]


def default_engine():
    from agent.llm import get_llm
    from agent.reranker import get_reranker
    from common.settings import get_settings
    from ingestion.indexer import AdvisoryIndex

    cfg = get_settings()
    if os.environ.get("CVEPATCHRAG_EMBEDDER", "fastembed") == "hashing":
        from ingestion.embedder import HashingEmbedder
        emb = HashingEmbedder()
    else:
        from ingestion.embedder import FastEmbedEmbedder
        emb = FastEmbedEmbedder(cache_dir=str(cfg.model_cache))
    index = AdvisoryIndex.from_settings(cfg, emb)      # shared get_qdrant_client()
    return TriageEngine(index, get_llm(cfg), get_reranker(cfg), cfg.target_python)


def to_response(report: RepoReport, source: str, commit: str | None) -> TriageResponse:
    packages = []
    for p in report.packages:
        a = p.alert
        findings = [FindingOut(
            advisory_id=f.advisory_id, all_ids=f.all_ids, verdict=f.verdict.value, reason=f.reason,
            summary=f.summary, severity=f.severity, cwe_ids=f.cwe_ids, version_status=f.version_status,
            relevance=round(f.relevance, 4), fixed_versions=f.fixed_versions, references=f.references,
            evidence=[SymbolEvidence(symbol=c.symbol, source=c.source, confidence=c.confidence,
                                     match=c.match, matched_sinks=c.matched_sinks,
                                     reachable=c.reachable, call_path=c.path)
                      for c in f.symbol_checks]) for f in p.findings]
        patch = None
        if p.patch:
            pp, g = p.patch, p.patch.guardrail
            patch = PatchOut(
                current_version=pp.current_version, target_version=pp.target_version,
                allowed_versions=pp.allowed_versions, priority=pp.priority, fixes=pp.fixes,
                unfixed=pp.unfixed, diff=pp.diff, files_changed=pp.files_changed,
                rationale=pp.rationale, citations=pp.citations, notes=pp.notes,
                guardrail=GuardrailOut(passed=g.passed, violations=g.violations,
                                       rationale_source=g.rationale_source, llm_version=g.llm_version,
                                       llm_version_accepted=g.llm_version_accepted))
        packages.append(PackageOut(
            package=a.package, display_name=a.display_name, version=a.version, specifier=a.specifier,
            version_confidence=a.version_confidence, import_names=a.import_names,
            called_symbols=a.called_symbols, advisory_ids=a.advisory_ids, findings=findings,
            patch=patch, trace=p.trace))
    return TriageResponse(repo=report.repo, source=source, commit=commit, llm=report.llm,
                          reranker=report.reranker, seconds=report.seconds,
                          summary=Summary(**report.summary()), packages=packages,
                          combined_diff=report.combined_diff)


def create_app(engine: TriageEngine | None = None, *, allowed_roots: list[Path] | None = None,
               git_hosts: tuple[str, ...] | None = None, git_runner=None) -> FastAPI:
    state: dict = {"engine": engine}
    lock = threading.Lock()
    roots = allowed_roots or default_roots()
    hosts = git_hosts or tuple(h.strip() for h in os.environ.get(
        "CVEPATCHRAG_GIT_HOSTS", ",".join(DEFAULT_GIT_HOSTS)).split(",") if h.strip())

    def get_engine() -> TriageEngine:
        if state["engine"] is None:
            with lock:
                if state["engine"] is None:
                    state["engine"] = default_engine()
        return state["engine"]

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.get_engine = get_engine
        yield            # the shared Qdrant client belongs to the process, not the app

    app = FastAPI(title="CVE-PatchRAG", version="0.5.0", lifespan=lifespan,
                  description="Reachability-aware CVE triage with citation-verified remediation.")
    app.state.get_engine = get_engine

    def _points(eng: TriageEngine) -> int:
        idx = eng.index
        return idx.count() if idx.client.collection_exists(idx.collection) else 0

    @app.get("/health", response_model=Health)
    def health():
        eng = get_engine()
        from common.settings import get_settings
        with lock:
            points = _points(eng)
        return Health(status="ok" if points else "empty-index",
                      qdrant_mode=get_settings().qdrant_mode, collection=eng.index.collection,
                      points=points, llm=eng.llm.name, reranker=eng.reranker.name,
                      embedder=eng.index.embedder.name)

    @app.post("/triage", response_model=TriageResponse)
    def triage(req: TriageRequest):           # sync: FastAPI runs it in its threadpool
        eng = get_engine()
        with lock:
            if _points(eng) == 0:
                raise HTTPException(503, "advisory index is empty: run ingestion first")
        try:
            if is_git_url(req.repo):
                with tempfile.TemporaryDirectory(prefix="cvepatchrag-") as tmp:
                    kw = {"runner": git_runner} if git_runner else {}
                    path, commit = clone(req.repo, req.ref, Path(tmp) / "repo", hosts, **kw)
                    with lock:
                        report = eng.analyze(path, req.entries, req.include_dev)
                    return to_response(report, "git", commit)
            if req.ref:
                raise RepoSourceError(400, "ref is only valid with a Git URL")
            path = resolve_local(req.repo, roots)
            with lock:
                report = eng.analyze(path, req.entries, req.include_dev)
            return to_response(report, "path", None)
        except RepoSourceError as e:
            raise HTTPException(e.status, e.detail)

    @app.post("/search", response_model=list[SearchHit])
    def search(req: SearchRequest):
        eng = get_engine()
        with lock:
            hits = eng.index.search(req.query, k=req.k, packages=req.packages)
        return [SearchHit(id=h.id, score=round(h.score, 4), match=h.match,
                          packages=h.payload.get("packages", []),
                          summary=h.payload.get("summary") or h.payload.get("details", "")[:200],
                          symbols=h.payload.get("symbols", [])) for h in hits]

    @app.get("/advisories/{advisory_id}")
    def advisory(advisory_id: str):
        eng = get_engine()
        with lock:
            p = eng.index.get(advisory_id)
        if p is None:
            raise HTTPException(404, "advisory not found")
        return jsonable(p)

    return app


app = create_app()
