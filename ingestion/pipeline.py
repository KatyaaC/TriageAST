"""
ingestion/pipeline.py — load → dedupe → enrich → extract symbols → index.

    python -m ingestion.pipeline --download                     # OSV PyPI zip -> Qdrant (settings)
    python -m ingestion.pipeline --source data/osv/PyPI-all.zip --nvd nvdcve-2.0-2024.json.gz
    python -m ingestion.pipeline --source tests/fixtures/osv --local --embedder hashing --dry-run

On Colab, point --checkpoint at Google Drive so progress survives a runtime reset:
    --checkpoint /content/drive/MyDrive/cvepatchrag/ingest.ckpt.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

from ingestion.dedupe import dedupe
from ingestion.indexer import AdvisoryIndex, Checkpoint, IngestReport
from ingestion.nvd import enrich, load_nvd
from ingestion.osv_loader import LoadStats, download_osv_zip, load_advisories
from ingestion.symbols import GitHubPatchFetcher, extract_symbols, symbol_coverage

log = logging.getLogger("ingestion")


def prepare(sources: list[str], nvd_files: list[str] | None = None, fetch=None,
            limit: int | None = None):
    """Everything before Qdrant. Returns (advisories, report_dict)."""
    load_stats = LoadStats()
    advisories, dd = dedupe(load_advisories(sources, load_stats))
    if limit:
        advisories = advisories[:limit]
    enriched = enrich(advisories, load_nvd(nvd_files)) if nvd_files else 0
    for a in advisories:
        extract_symbols(a, fetch=fetch)
    report = {
        "records_loaded": load_stats.records,
        "load_errors": load_stats.errors[:20],
        "dedupe": asdict(dd),
        "nvd_enriched": enriched,
        "symbol_sources": symbol_coverage(advisories),
    }
    return advisories, report


def run(sources: list[str], *, nvd_files: list[str] | None = None, fetch_patches: bool = False,
        embedder=None, index: AdvisoryIndex | None = None, checkpoint_path: str | Path | None = None,
        batch_size: int = 64, limit: int | None = None, recreate: bool = False) -> dict:
    """In-process ingestion. Use this from the notebook instead of `!python -m`
    when Qdrant runs in local path mode: the kernel already holds the folder
    lock, so a subprocess could not open it."""
    from common.settings import get_settings
    import os

    cfg = get_settings()
    fetch = (GitHubPatchFetcher(cfg.data_dir / "patch-cache", token=os.environ.get("GITHUB_TOKEN"))
             if fetch_patches else None)
    advisories, report = prepare(sources, nvd_files, fetch, limit)
    if embedder is None:
        from ingestion.embedder import FastEmbedEmbedder
        embedder = FastEmbedEmbedder(cache_dir=str(cfg.model_cache))
    index = index or AdvisoryIndex.from_settings(cfg, embedder)
    index.ensure_collection(recreate=recreate)
    ckpt = Checkpoint(Path(checkpoint_path) if checkpoint_path else cfg.data_dir / "ingest.ckpt.json",
                      index.collection, embedder.name)
    if recreate:
        ckpt.reset()

    def progress(r: IngestReport) -> None:
        log.info("batch %d: upserted %d / %d (skipped %d unchanged)",
                 r.batches, r.upserted, len(advisories), r.skipped_unchanged)

    ing = index.bulk_load(advisories, ckpt, batch_size=batch_size, progress=progress)
    report["ingest"] = asdict(ing)
    report["points_in_collection"] = index.count()
    return report


def main(argv: list[str] | None = None) -> int:
    from common.settings import get_settings

    ap = argparse.ArgumentParser(description="Ingest OSV/GHSA advisories into Qdrant.")
    ap.add_argument("--source", action="append", default=[], help="zip / dir / file (repeatable)")
    ap.add_argument("--download", action="store_true", help="fetch the OSV PyPI zip first")
    ap.add_argument("--nvd", action="append", default=[], help="NVD JSON 2.0 file(s), .gz ok")
    ap.add_argument("--fetch-patches", action="store_true", help="mine fix commits on GitHub")
    ap.add_argument("--embedder", choices=["fastembed", "hashing"], default="fastembed")
    ap.add_argument("--local", action="store_true", help="in-memory Qdrant, ignore settings")
    ap.add_argument("--recreate", action="store_true", help="drop and rebuild the collection")
    ap.add_argument("--checkpoint", help="checkpoint path (default: <data_dir>/ingest.ckpt.json)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--limit", type=int, help="index only the first N advisories (smoke tests)")
    ap.add_argument("--dry-run", action="store_true", help="stop before Qdrant; print the report")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = get_settings()
    sources = list(args.source)
    if args.download:
        sources.append(str(download_osv_zip(cfg.data_dir / "osv")))
    if not sources:
        ap.error("give --source or --download")

    fetch = None
    if args.fetch_patches:
        import os
        fetch = GitHubPatchFetcher(cfg.data_dir / "patch-cache", token=os.environ.get("GITHUB_TOKEN"))

    advisories, report = prepare(sources, args.nvd, fetch, args.limit)
    log.info("prepared %d advisories", len(advisories))
    if args.dry_run:
        print(json.dumps(report, indent=2))
        return 0

    if args.embedder == "hashing":
        from ingestion.embedder import HashingEmbedder
        embedder = HashingEmbedder()
    else:
        from ingestion.embedder import FastEmbedEmbedder
        embedder = FastEmbedEmbedder(cache_dir=str(cfg.model_cache))

    if args.local:
        from qdrant_client import QdrantClient
        index = AdvisoryIndex(QdrantClient(":memory:"), cfg.qdrant_collection, embedder)
    else:
        index = AdvisoryIndex.from_settings(cfg, embedder)
    index.ensure_collection(recreate=args.recreate)

    ckpt = Checkpoint(Path(args.checkpoint) if args.checkpoint else cfg.data_dir / "ingest.ckpt.json",
                      cfg.qdrant_collection, embedder.name)
    if args.recreate:
        ckpt.reset()

    def progress(r: IngestReport) -> None:
        log.info("batch %d: upserted %d / %d (skipped %d unchanged)",
                 r.batches, r.upserted, len(advisories), r.skipped_unchanged)

    ing = index.bulk_load(advisories, ckpt, batch_size=args.batch_size, progress=progress)
    report["ingest"] = asdict(ing)
    report["points_in_collection"] = index.count()
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
