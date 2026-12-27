"""
common/settings.py — one place to read configuration, wherever we run.

Lookup order per key:  environment variable  →  Colab secret (🔑 sidebar)  →  default

Qdrant modes (first match wins):
  path    QDRANT_PATH=/content/drive/MyDrive/CVE-PatchRAG/qdrant_db   (Colab default: on-disk, Drive)
  cloud   QDRANT_URL=https://<cluster>.cloud.qdrant.io:6333 + QDRANT_API_KEY
  server  QDRANT_URL=http://localhost:6333                           (docker compose)
  memory  nothing set, or QDRANT_PATH=":memory:"                     (unit tests)

LLM modes (CVEPATCHRAG_LLM):
  auto    Gemini when GEMINI_API_KEY is set, else the deterministic mock (default)
  gemini  Gemini or fail loudly
  mock    never call an API (tests, offline demos)
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

COLAB_QDRANT_PATH = "/content/drive/MyDrive/CVE-PatchRAG/qdrant_db"
COLAB_RESULTS_DIR = "/content/drive/MyDrive/CVE-PatchRAG/eval_results"


def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def _colab_secret(key: str) -> str | None:
    try:
        from google.colab import userdata
        return userdata.get(key)
    except Exception:   # ImportError, SecretNotFoundError, NotebookAccessError
        return None


def _get(key: str, default: str | None = None) -> str | None:
    val = os.environ.get(key)
    if val:
        return val
    return _colab_secret(key) or default


@dataclass(frozen=True)
class Settings:
    qdrant_url: str | None
    qdrant_api_key: str | None
    qdrant_path: str | None
    qdrant_collection: str
    data_dir: Path
    model_cache: Path
    target_python: str
    gemini_api_key: str | None
    gemini_model: str
    llm_mode: str
    reranker: str
    results_dir: Path

    @property
    def qdrant_mode(self) -> Literal["path", "cloud", "server", "memory"]:
        if self.qdrant_path and self.qdrant_path != ":memory:":
            return "path"
        if self.qdrant_url and self.qdrant_url not in ("local", ":memory:"):
            return "cloud" if self.qdrant_api_key or "cloud.qdrant.io" in self.qdrant_url else "server"
        return "memory"

    def redacted(self) -> dict:
        """Safe to print in a notebook: never shows keys."""
        return {
            "qdrant_mode": self.qdrant_mode, "qdrant_path": self.qdrant_path,
            "qdrant_url": self.qdrant_url, "qdrant_api_key": "set" if self.qdrant_api_key else None,
            "qdrant_collection": self.qdrant_collection, "data_dir": str(self.data_dir),
            "model_cache": str(self.model_cache), "target_python": self.target_python,
            "gemini_api_key": "set" if self.gemini_api_key else None,
            "gemini_model": self.gemini_model, "llm_mode": self.llm_mode, "reranker": self.reranker, "results_dir": str(self.results_dir),
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    colab = in_colab()
    url = _get("QDRANT_URL")
    # Drive path is the Colab default unless the user explicitly configured a server/cloud URL
    default_path = COLAB_QDRANT_PATH if colab and not url else None
    base = Path("/content/cvepatchrag-data") if colab else Path("data")
    data_dir = Path(_get("CVEPATCHRAG_DATA_DIR", str(base)))
    return Settings(
        qdrant_url=url,
        qdrant_api_key=_get("QDRANT_API_KEY"),
        qdrant_path=_get("QDRANT_PATH", default_path),
        qdrant_collection=_get("QDRANT_COLLECTION", "advisories"),
        data_dir=data_dir,
        model_cache=Path(_get("FASTEMBED_CACHE_PATH", str(data_dir / "models"))),
        target_python=_get("TARGET_PYTHON", "3.11"),
        gemini_api_key=_get("GEMINI_API_KEY"),
        gemini_model=_get("GEMINI_MODEL", "gemini-2.5-flash"),
        llm_mode=(_get("CVEPATCHRAG_LLM", "auto") or "auto").lower(),
        reranker=(_get("CVEPATCHRAG_RERANKER", "auto") or "auto").lower(),
        results_dir=Path(_get("CVEPATCHRAG_RESULTS_DIR",
                              COLAB_RESULTS_DIR if colab else "eval/results")),
    )


# --------------------------------------------------------------------------- #
# Qdrant client (one per storage path)
# --------------------------------------------------------------------------- #

_clients: dict[str, object] = {}
_lock = threading.Lock()


def get_qdrant_client(settings: Settings | None = None):
    """Shared client per storage location.

    Local persistent mode takes an exclusive lock on its folder: a second
    QdrantClient(path=...) in the same kernel raises, and so does a
    `!python -m ingestion.pipeline` subprocess while the notebook holds one.
    Always go through this function inside the notebook, and call
    close_qdrant_client() before handing the folder to another process."""
    from qdrant_client import QdrantClient

    s = settings or get_settings()
    mode = s.qdrant_mode
    key = {"path": f"path:{s.qdrant_path}", "memory": "memory"}.get(mode, f"url:{s.qdrant_url}")
    with _lock:
        if key not in _clients:
            if mode == "path":
                Path(s.qdrant_path).mkdir(parents=True, exist_ok=True)
                _clients[key] = QdrantClient(path=s.qdrant_path)
            elif mode == "memory":
                _clients[key] = QdrantClient(":memory:")
            else:
                _clients[key] = QdrantClient(url=s.qdrant_url, api_key=s.qdrant_api_key, timeout=60)
        return _clients[key]


def close_qdrant_client() -> None:
    """Release every cached client (flushes and unlocks local storage)."""
    with _lock:
        for c in _clients.values():
            try:
                c.close()
            except Exception:
                pass
        _clients.clear()
