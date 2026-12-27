import sys
import types
from pathlib import Path

import pytest

from common import settings as s


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for k in ("QDRANT_URL", "QDRANT_API_KEY", "QDRANT_COLLECTION", "CVEPATCHRAG_DATA_DIR",
              "FASTEMBED_CACHE_PATH", "TARGET_PYTHON", "QDRANT_PATH", "GEMINI_API_KEY",
              "GEMINI_MODEL", "CVEPATCHRAG_LLM", "CVEPATCHRAG_RERANKER"):
        monkeypatch.delenv(k, raising=False)
    s.get_settings.cache_clear()
    yield
    s.get_settings.cache_clear()


def fake_colab(monkeypatch, secrets: dict[str, str]):
    google = types.ModuleType("google")
    colab = types.ModuleType("google.colab")
    userdata = types.SimpleNamespace(get=lambda k: secrets[k] if k in secrets
                                     else (_ for _ in ()).throw(KeyError(k)))
    colab.userdata = userdata
    google.colab = colab
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)


def test_defaults_are_memory_mode():
    cfg = s.get_settings()
    assert cfg.qdrant_mode == "memory" and cfg.qdrant_collection == "advisories"
    assert cfg.llm_mode == "auto" and cfg.gemini_model == "gemini-2.5-flash"
    assert cfg.data_dir == Path("data")


def test_env_server_mode(monkeypatch):
    monkeypatch.setenv("QDRANT_URL", "http://localhost:6333")
    assert s.get_settings().qdrant_mode == "server"


def test_colab_defaults_to_drive_path(monkeypatch):
    fake_colab(monkeypatch, {"GEMINI_API_KEY": "g-secret"})
    cfg = s.get_settings()
    assert cfg.qdrant_mode == "path" and cfg.qdrant_path == s.COLAB_QDRANT_PATH
    assert cfg.gemini_api_key == "g-secret" and "g-secret" not in str(cfg.redacted())


def test_shared_path_client_and_persistence(monkeypatch, tmp_path):
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "db"))
    cfg = s.get_settings()
    c1, c2 = s.get_qdrant_client(cfg), s.get_qdrant_client(cfg)
    assert c1 is c2                                   # second QdrantClient(path) would raise
    from qdrant_client import models
    c1.create_collection("x", vectors_config=models.VectorParams(size=2, distance=models.Distance.DOT))
    c1.upsert("x", [models.PointStruct(id=1, vector=[1.0, 0.0])])
    s.close_qdrant_client()
    reopened = s.get_qdrant_client(cfg)
    assert reopened is not c1 and reopened.count("x").count == 1
    s.close_qdrant_client()


def test_colab_secrets_give_cloud_mode(monkeypatch):
    fake_colab(monkeypatch, {"QDRANT_URL": "https://abc.eu-central.aws.cloud.qdrant.io:6333",
                             "QDRANT_API_KEY": "sk-secret"})
    cfg = s.get_settings()
    assert cfg.qdrant_mode == "cloud"
    assert cfg.data_dir == Path("/content/cvepatchrag-data")
    assert "sk-secret" not in str(cfg.redacted())


def test_env_overrides_colab_secret(monkeypatch):
    fake_colab(monkeypatch, {"QDRANT_COLLECTION": "from-secret"})
    monkeypatch.setenv("QDRANT_COLLECTION", "from-env")
    assert s.get_settings().qdrant_collection == "from-env"
