"""Qdrant indexer, checkpointing, alias drift, hybrid search, NVD and the
pipeline — all against Qdrant's in-memory mode with the hashing embedder."""

from __future__ import annotations

import copy
import gzip
import json
import os
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from ingestion.dedupe import dedupe
from ingestion.embedder import HashingEmbedder
from ingestion.indexer import AdvisoryIndex, Checkpoint, canonical_id, point_id, with_retry
from ingestion.models import Advisory
from ingestion.nvd import enrich, load_nvd
from ingestion.osv_loader import parse_osv
from ingestion.pipeline import main as pipeline_main, prepare

OSV = Path(__file__).parent / "fixtures" / "osv"


@pytest.fixture(scope="module")
def prepared():
    advs, report = prepare([str(OSV)])
    return advs, report


@pytest.fixture
def advs(prepared):
    return copy.deepcopy(prepared[0])


@pytest.fixture
def index():
    idx = AdvisoryIndex(QdrantClient(":memory:"), "advisories", HashingEmbedder(),
                        sleep=lambda s: None)
    idx.ensure_collection()
    return idx


class CountingEmbedder(HashingEmbedder):
    def __init__(self, fail_on_call: int | None = None):
        super().__init__()
        self.calls = 0
        self.texts = 0
        self.fail_on_call = fail_on_call

    def dense(self, texts):
        self.calls += 1
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise ConnectionError("Colab runtime disconnected")
        self.texts += len(texts)
        return super().dense(texts)


def synthetic(n: int) -> list[Advisory]:
    return [parse_osv({"id": f"PYSEC-2099-{i}", "summary": f"bug {i} in pkg{i}",
                       "affected": [{"package": {"name": f"pkg{i}", "ecosystem": "PyPI"}}]})
            for i in range(n)]


# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #

def test_collection_schema(index):
    info = index.client.get_collection("advisories")
    assert info.config.params.vectors["dense"].size == 128
    assert "bm25" in info.config.params.sparse_vectors


def test_dimension_mismatch_is_refused(index):
    other = AdvisoryIndex(index.client, "advisories", HashingEmbedder(dim=64))
    with pytest.raises(ValueError, match="recreate"):
        other.ensure_collection()
    other.ensure_collection(recreate=True)
    assert other.client.get_collection("advisories").config.params.vectors["dense"].size == 64


# --------------------------------------------------------------------------- #
# Bulk load + checkpoint
# --------------------------------------------------------------------------- #

def test_bulk_load_one_point_per_vulnerability(index, advs, prepared):
    rep = index.bulk_load(advs, batch_size=2)
    assert (rep.total, rep.upserted, rep.batches) == (4, 4, 2)
    assert index.count() == 4                    # 8 records, 1 withdrawn, 1 npm, 2 twin pairs
    assert prepared[1]["dedupe"]["merged_groups"] == 2


def test_point_ids_are_deterministic_and_rerun_is_idempotent(index, advs):
    index.bulk_load(advs)
    index.bulk_load(copy.deepcopy(advs))
    assert index.count() == 4
    assert point_id("cve-2020-1747") == point_id("CVE-2020-1747")


def test_checkpoint_skips_unchanged_and_reembeds_changed(tmp_path, advs):
    emb = CountingEmbedder()
    idx = AdvisoryIndex(QdrantClient(":memory:"), "c", emb)
    idx.ensure_collection()
    ck = Checkpoint(tmp_path / "ck.json", "c", emb.name)
    idx.bulk_load(advs, ck, batch_size=2)
    assert emb.texts == 4

    again = copy.deepcopy(advs)
    again[0].summary = "updated upstream"
    rep = idx.bulk_load(again, Checkpoint(tmp_path / "ck.json", "c", emb.name), batch_size=2)
    assert (rep.skipped_unchanged, rep.upserted) == (3, 1) and emb.texts == 5
    assert idx.count() == 4


def test_resume_after_disconnect(tmp_path):
    data = synthetic(10)
    client = QdrantClient(":memory:")
    crashing = CountingEmbedder(fail_on_call=3)          # dies on the 3rd batch
    idx = AdvisoryIndex(client, "c", crashing)
    idx.ensure_collection()
    ck_path = tmp_path / "drive" / "ck.json"
    with pytest.raises(ConnectionError):
        idx.bulk_load(data, Checkpoint(ck_path, "c", crashing.name), batch_size=3)
    saved = json.loads(ck_path.read_text())["done"]
    assert len(saved) == 6 and client.count("c").count == 6      # 2 batches durable

    fresh = CountingEmbedder()
    rep = AdvisoryIndex(client, "c", fresh).bulk_load(
        synthetic(10), Checkpoint(ck_path, "c", fresh.name), batch_size=3)
    assert (rep.skipped_unchanged, rep.upserted, fresh.texts) == (6, 4, 4)
    assert client.count("c").count == 10
    assert not (tmp_path / "drive" / "ck.json.tmp").exists()   # atomic write cleaned up


def test_checkpoint_reset_when_collection_was_wiped(tmp_path, index, advs):
    ck = Checkpoint(tmp_path / "ck.json", "advisories", index.embedder.name)
    index.bulk_load(advs, ck)
    index.ensure_collection(recreate=True)
    rep = index.bulk_load(copy.deepcopy(advs), Checkpoint(tmp_path / "ck.json", "advisories",
                                                          index.embedder.name))
    assert rep.upserted == 4 and index.count() == 4


def test_checkpoint_ignored_for_other_embedder_or_corrupt(tmp_path):
    p = tmp_path / "ck.json"
    ck = Checkpoint(p, "c", "model-a")
    ck.done = {"X": "h"}
    ck.save()
    assert Checkpoint(p, "c", "model-b").done == {}
    assert Checkpoint(p, "other-collection", "model-a").done == {}
    assert Checkpoint(p, "c", "model-a").done == {"X": "h"}
    p.write_text("{corrupt")
    assert Checkpoint(p, "c", "model-a").done == {}


def test_retry_backoff():
    calls, sleeps = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise TimeoutError("cloud blip")
        return "ok"

    assert with_retry(flaky, sleep=sleeps.append, base_delay=0.5) == "ok"
    assert sleeps == [0.5, 1.0]
    with pytest.raises(TimeoutError):
        with_retry(lambda: (_ for _ in ()).throw(TimeoutError()), attempts=2, sleep=lambda s: None)


# --------------------------------------------------------------------------- #
# Alias drift
# --------------------------------------------------------------------------- #

def test_alias_drift_replaces_old_point(index):
    # Week 1: only the PYSEC record exists -> display id PYSEC-2020-96
    alone, _ = dedupe([parse_osv({"id": "PYSEC-2020-96", "aliases": ["GHSA-6757-jp84-gxfx"],
                                  "affected": [{"package": {"name": "pyyaml", "ecosystem": "PyPI"}}]})])
    assert alone[0].id == "GHSA-6757-jp84-gxfx"
    index.bulk_load(alone)
    # Week 2: GHSA twin with the CVE alias arrives -> display id becomes the CVE
    both, _ = dedupe([
        parse_osv({"id": "PYSEC-2020-96", "aliases": ["GHSA-6757-jp84-gxfx"],
                   "affected": [{"package": {"name": "pyyaml", "ecosystem": "PyPI"}}]}),
        parse_osv({"id": "GHSA-6757-jp84-gxfx", "aliases": ["CVE-2020-1747"]})])
    rep = index.bulk_load(both)
    assert rep.stale_points_removed == 1
    assert index.count() == 1 and index.get("PYSEC-2020-96")["id"] == "CVE-2020-1747"


# --------------------------------------------------------------------------- #
# Search
# --------------------------------------------------------------------------- #

@pytest.fixture
def loaded(index, advs):
    index.bulk_load(advs)
    return index


@pytest.mark.parametrize("query", [
    "GHSA-6757-JP84-GXFX", "pysec-2020-96", "CVE-2020-1747 yaml",
    "yaml full_load arbitrary code execution", "jwt decode claim bypass",
    "hash collision json object keys", "deserialization", "PyYAML PYSEC GHSA CVE",
])
def test_no_duplicate_hits_for_twins(loaded, query):
    hits = loaded.search(query, k=10)
    assert len({h.id for h in hits}) == len(hits)
    assert len({tuple(h.payload["all_ids"]) for h in hits}) == len(hits)


@pytest.mark.parametrize("query,expected", [
    ("GHSA-6757-JP84-GXFX", "CVE-2020-1747"),          # wrong case still exact
    ("what about pysec-2026-4403?", "CVE-2026-111182"),
])
def test_exact_id_fast_path(loaded, query, expected):
    top = loaded.search(query, k=3)[0]
    assert (top.id, top.match, top.score) == (expected, "exact-id", 1.0)


def test_semantic_and_lexical_ranking(loaded):
    assert loaded.search("yaml full_load arbitrary code execution", k=1)[0].id == "CVE-2020-1747"
    assert loaded.search("jwt decode claim verification bypass", k=1)[0].id == "CVE-2026-103001"
    assert loaded.search("hash collision json keys", k=1)[0].id == "CVE-2026-111182"


def test_exact_symbol_and_package_filter(loaded):
    top = loaded.search("anything", k=3, symbols=["orjson.loads"])[0]
    assert (top.id, top.match) == ("CVE-2026-111182", "exact-symbol")
    hits = loaded.search("arbitrary code execution", k=10, packages=["pyjwt"])
    assert {h.id for h in hits} == {"CVE-2026-103001"}


def test_payload_contents(loaded):
    p = loaded.get("GHSA-8w9h-qcf8-jg86")
    assert p["symbols"] == ["orjson.loads"] and p["fixed_versions"] == {"orjson": []}
    assert all(r["type"] != "GIT" for a in p["affected"] for r in a["ranges"])
    assert canonical_id("ghsa-8W9H-qcf8-JG86") == "GHSA-8w9h-qcf8-jg86"
    assert loaded.get("CVE-1999-0000") is None


# --------------------------------------------------------------------------- #
# NVD
# --------------------------------------------------------------------------- #

def test_nvd_enrichment_fills_gaps_only(tmp_path, advs):
    nvd = {"vulnerabilities": [{"cve": {
        "id": "CVE-2026-103001",
        "descriptions": [{"lang": "en", "value": "PyJWT options mutation."}],
        "weaknesses": [{"description": [{"lang": "en", "value": "CWE-287"},
                                        {"lang": "en", "value": "NVD-CWE-noinfo"}]}],
        "metrics": {"cvssMetricV31": [{"type": "Primary", "cvssData": {
            "baseScore": 7.4, "baseSeverity": "HIGH", "vectorString": "CVSS:3.1/AV:N/AC:H"}}]}}},
        {"cve": {"id": "CVE-2020-1747", "metrics": {"cvssMetricV31": [{"cvssData": {
            "baseScore": 9.8, "baseSeverity": "MEDIUM"}}]}}}]}
    f = tmp_path / "nvd.json.gz"
    f.write_bytes(gzip.compress(json.dumps(nvd).encode()))
    by_id = {a.id: a for a in advs}
    assert enrich(advs, load_nvd([f])) == 2
    jwt = by_id["CVE-2026-103001"]
    assert jwt.cwe_ids == {"CWE-287"} and jwt.cvss_score == 7.4 and jwt.severity == "HIGH"
    assert by_id["CVE-2020-1747"].severity == "CRITICAL"         # curated GHSA label kept


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #

def test_prepare_report(prepared):
    _, r = prepared
    assert r["records_loaded"] == 8 and r["dedupe"]["groups"] == 4
    assert r["symbol_sources"]["osv-imports"] == 1


def test_pipeline_cli_dry_run_and_local(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.setenv("CVEPATCHRAG_DATA_DIR", str(tmp_path))
    from common.settings import get_settings
    get_settings.cache_clear()
    assert pipeline_main(["--source", str(OSV), "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["dedupe"]["groups"] == 4
    assert pipeline_main(["--source", str(OSV), "--local", "--embedder", "hashing",
                          "--batch-size", "2", "--checkpoint", str(tmp_path / "ck.json")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["points_in_collection"] == 4 and out["ingest"]["batches"] == 2
    assert len(json.loads((tmp_path / "ck.json").read_text())["done"]) == 4
    get_settings.cache_clear()


@pytest.mark.skipif(not os.environ.get("CVEPATCHRAG_FASTEMBED_TEST"),
                    reason="downloads ~150 MB of ONNX models; run on Colab")
def test_fastembed_end_to_end(advs):
    from ingestion.embedder import FastEmbedEmbedder
    idx = AdvisoryIndex(QdrantClient(":memory:"), "fe", FastEmbedEmbedder())
    idx.ensure_collection()
    idx.bulk_load(advs)
    assert idx.search("unsafe YAML deserialization remote code execution", k=1)[0].id == "CVE-2020-1747"


def test_reconcile_drops_checkpoint_entries_missing_from_qdrant(tmp_path, index, advs):
    """Drive mode: checkpoint JSON and Qdrant's sqlite sync independently, so after a
    crash the checkpoint may list points the database never persisted."""
    ck = Checkpoint(tmp_path / "ck.json", "advisories", index.embedder.name)
    index.bulk_load(advs, ck)
    from qdrant_client import models
    lost = advs[0]
    index.client.delete("advisories", points_selector=models.PointIdsList(points=[point_id(lost.id)]))
    resumed = Checkpoint(tmp_path / "ck.json", "advisories", index.embedder.name)
    rep = index.bulk_load(copy.deepcopy(advs), resumed)
    assert (rep.upserted, rep.skipped_unchanged) == (1, 3) and index.count() == 4
