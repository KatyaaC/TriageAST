"""
ingestion/indexer.py — Qdrant hybrid index with a crash-safe bulk loader.

Collection layout
-----------------
  vectors:  "dense"  cosine, dim from the embedder
            "bm25"   sparse, Modifier.IDF (Qdrant computes IDF from the live corpus)
  payload:  Advisory.to_payload()  +  keyword indexes on all_ids, packages,
            symbols, cwe_ids, severity (exact filters for the retriever node)
  point id: uuid5(display id)  → re-running ingestion overwrites, never duplicates

Checkpointing (Colab disconnects)
---------------------------------
After every successful batch upsert, the checkpoint JSON records
{display_id: content_hash} and is atomically replaced (write tmp → fsync →
rename). On restart, advisories whose hash matches are skipped without
re-embedding. A half-finished batch is simply replayed: upserts are idempotent.
Put the checkpoint on Google Drive to survive a full runtime reset.

Alias drift
-----------
If PYSEC-X was indexed alone last week and today its CVE alias appears, the
group's display id changes (PYSEC-X → CVE-Y) and so does its point id. Each
batch therefore deletes points that share any id with the batch but have a
different point id. Without that, hybrid search would return both.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

from qdrant_client import QdrantClient, models

from ingestion.embedder import Embedder
from ingestion.models import ID_PATTERN, Advisory

log = logging.getLogger(__name__)

DENSE = "dense"
SPARSE = "bm25"
POINT_NAMESPACE = uuid.UUID("6f1c3b8e-3f53-4d2b-9a43-5c1a0e9d7b21")
KEYWORD_FIELDS = ("all_ids", "packages", "symbols", "cwe_ids", "severity")


def point_id(display_id: str) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, display_id.upper()))


def canonical_id(raw: str) -> str:
    """CVE-/PYSEC- upper case; GHSA keeps its lowercase body."""
    up = raw.upper()
    if up.startswith("GHSA-"):
        return "GHSA-" + raw[5:].lower()
    return up


# --------------------------------------------------------------------------- #
# Checkpoint
# --------------------------------------------------------------------------- #

class Checkpoint:
    VERSION = 1

    def __init__(self, path: str | Path, collection: str, embedder_name: str) -> None:
        self.path = Path(path)
        self.collection, self.embedder_name = collection, embedder_name
        self.done: dict[str, str] = {}
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text())
            except json.JSONDecodeError:
                log.warning("corrupt checkpoint %s; starting fresh", self.path)
                data = {}
            if (data.get("version") == self.VERSION and data.get("collection") == collection
                    and data.get("embedder") == embedder_name):
                self.done = dict(data.get("done", {}))
            elif data:
                log.warning("checkpoint is for another collection/embedder; ignoring it")

    def is_done(self, adv: Advisory) -> bool:
        return self.done.get(adv.id) == adv.content_hash()

    def mark(self, advs: Iterable[Advisory]) -> None:
        for a in advs:
            self.done[a.id] = a.content_hash()

    def reset(self) -> None:
        self.done = {}
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with tmp.open("w") as f:
            json.dump({"version": self.VERSION, "collection": self.collection,
                       "embedder": self.embedder_name, "done": self.done}, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)


# --------------------------------------------------------------------------- #
# Retry
# --------------------------------------------------------------------------- #

def with_retry(fn: Callable, *, attempts: int = 5, base_delay: float = 1.0,
               sleep: Callable[[float], None] = time.sleep, what: str = "qdrant call"):
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:   # network / 5xx / timeouts from Qdrant Cloud
            if i == attempts - 1:
                raise
            delay = base_delay * 2 ** i
            log.warning("%s failed (%s); retry %d/%d in %.1fs", what, e, i + 1, attempts - 1, delay)
            sleep(delay)


# --------------------------------------------------------------------------- #
# Index
# --------------------------------------------------------------------------- #

@dataclass
class IngestReport:
    total: int = 0
    upserted: int = 0
    skipped_unchanged: int = 0
    batches: int = 0
    stale_points_removed: int = 0
    seconds: float = 0.0


@dataclass
class Hit:
    id: str
    score: float
    match: str                       # exact-id | exact-symbol | hybrid
    payload: dict = field(repr=False)


class AdvisoryIndex:
    def __init__(self, client: QdrantClient, collection: str, embedder: Embedder,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.client, self.collection, self.embedder = client, collection, embedder
        self._sleep = sleep

    @classmethod
    def from_settings(cls, settings, embedder: Embedder) -> "AdvisoryIndex":
        from common.settings import get_qdrant_client
        return cls(get_qdrant_client(settings), settings.qdrant_collection, embedder)

    # ---- schema ----------------------------------------------------------------- #

    def ensure_collection(self, recreate: bool = False) -> None:
        exists = self.client.collection_exists(self.collection)
        if exists and recreate:
            self.client.delete_collection(self.collection)
            exists = False
        if exists:
            info = self.client.get_collection(self.collection)
            vecs = info.config.params.vectors
            dim = vecs[DENSE].size if isinstance(vecs, dict) and DENSE in vecs else None
            sparse = info.config.params.sparse_vectors or {}
            if dim != self.embedder.dense_dim or SPARSE not in sparse:
                raise ValueError(
                    f"collection {self.collection!r} has dense dim {dim} / sparse "
                    f"{list(sparse)}; embedder needs {self.embedder.dense_dim} + {SPARSE!r}. "
                    "Re-run with recreate=True (or --recreate).")
            return
        self.client.create_collection(
            self.collection,
            vectors_config={DENSE: models.VectorParams(size=self.embedder.dense_dim,
                                                       distance=models.Distance.COSINE)},
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
            on_disk_payload=True,            # keeps Qdrant Cloud free-tier RAM for vectors
        )
        with warnings.catch_warnings():       # local mode: indexes are a no-op, that's fine
            warnings.simplefilter("ignore", UserWarning)
            for f in KEYWORD_FIELDS:
                self.client.create_payload_index(self.collection, f,
                                                 field_schema=models.PayloadSchemaType.KEYWORD)

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    def existing_point_ids(self, ids: Sequence[str], chunk: int = 512) -> set[str]:
        found: set[str] = set()
        for i in range(0, len(ids), chunk):
            pts = self.client.retrieve(self.collection, ids=list(ids[i:i + chunk]),
                                       with_payload=False, with_vectors=False)
            found.update(str(p.id) for p in pts)
        return found

    def reconcile(self, checkpoint: "Checkpoint") -> int:
        """Drop checkpoint entries whose point is missing from the collection.

        Needed for local mode on Google Drive: the checkpoint JSON and Qdrant's
        sqlite file sync to Drive independently, so after a crash the checkpoint
        can claim batches the database never persisted. Returns entries dropped."""
        if not checkpoint.done:
            return 0
        wanted = {point_id(i): i for i in checkpoint.done}
        present = self.existing_point_ids(list(wanted))
        missing = [adv_id for pid, adv_id in wanted.items() if pid not in present]
        for adv_id in missing:
            checkpoint.done.pop(adv_id, None)
        if missing:
            log.warning("checkpoint listed %d advisories missing from Qdrant; re-indexing them",
                        len(missing))
            checkpoint.save()
        return len(missing)

    def by_package(self, package: str, limit: int = 10_000) -> list[dict]:
        """Every advisory for a package: exhaustive, not top-k. Recall for
        version matching must never depend on embedding quality."""
        out, offset = [], None
        flt = models.Filter(must=[models.FieldCondition(key="packages",
                                                        match=models.MatchValue(value=package))])
        while len(out) < limit:
            pts, offset = self.client.scroll(self.collection, scroll_filter=flt, limit=256,
                                             offset=offset, with_payload=True)
            out.extend(p.payload for p in pts)
            if offset is None:
                break
        return out

    # ---- writes ---------------------------------------------------------------------- #

    def _points(self, advs: Sequence[Advisory]) -> list[models.PointStruct]:
        dense = self.embedder.dense([a.dense_text() for a in advs])
        sparse = self.embedder.sparse([a.bm25_text() for a in advs])
        return [
            models.PointStruct(
                id=point_id(a.id),
                vector={DENSE: d, SPARSE: models.SparseVector(indices=s[0], values=s[1])},
                payload=a.to_payload())
            for a, d, s in zip(advs, dense, sparse)
        ]

    def upsert_batch(self, advs: Sequence[Advisory]) -> int:
        """Embed + upsert one batch, then drop stale alias points. Returns the
        number of stale points removed."""
        points = self._points(advs)
        with_retry(lambda: self.client.upsert(self.collection, points=points, wait=True),
                   sleep=self._sleep, what="upsert")
        ids = sorted({i for a in advs for i in a.all_ids})
        stale_filter = models.Filter(
            must=[models.FieldCondition(key="all_ids", match=models.MatchAny(any=ids))],
            must_not=[models.HasIdCondition(has_id=[p.id for p in points])])
        stale = with_retry(lambda: self.client.count(self.collection, count_filter=stale_filter,
                                                     exact=True).count,
                           sleep=self._sleep, what="count stale")
        if stale:
            with_retry(lambda: self.client.delete(
                self.collection, points_selector=models.FilterSelector(filter=stale_filter), wait=True),
                sleep=self._sleep, what="delete stale")
        return stale

    def bulk_load(self, advisories: Iterable[Advisory], checkpoint: Checkpoint | None = None,
                  batch_size: int = 64, progress: Callable[[IngestReport], None] | None = None
                  ) -> IngestReport:
        t0 = time.monotonic()
        report = IngestReport()
        if checkpoint is not None and checkpoint.done:
            if self.count() == 0:
                log.warning("collection is empty but checkpoint is not; resetting checkpoint")
                checkpoint.reset()
            else:
                self.reconcile(checkpoint)

        batch: list[Advisory] = []

        def flush() -> None:
            if not batch:
                return
            report.stale_points_removed += self.upsert_batch(batch)
            report.upserted += len(batch)
            report.batches += 1
            if checkpoint is not None:
                checkpoint.mark(batch)
                checkpoint.save()               # durable BEFORE we move on
            if progress:
                progress(report)
            batch.clear()

        for adv in advisories:
            report.total += 1
            if checkpoint is not None and checkpoint.is_done(adv):
                report.skipped_unchanged += 1
                continue
            batch.append(adv)
            if len(batch) >= batch_size:
                flush()
        flush()
        report.seconds = round(time.monotonic() - t0, 2)
        return report

    # ---- reads --------------------------------------------------------------------- #

    def get(self, any_id: str) -> dict | None:
        points, _ = self.client.scroll(
            self.collection, limit=1, with_payload=True,
            scroll_filter=models.Filter(must=[models.FieldCondition(
                key="all_ids", match=models.MatchValue(value=canonical_id(any_id)))]))
        return points[0].payload if points else None

    def search(self, query: str, k: int = 10, packages: Sequence[str] | None = None,
               symbols: Sequence[str] | None = None) -> list[Hit]:
        """Exact lookups first (ids in the query, symbols the caller passes),
        then BM25 + dense fused with RRF. Results are unique per advisory."""
        base = []
        if packages:
            base.append(models.FieldCondition(key="packages", match=models.MatchAny(any=list(packages))))
        flt = models.Filter(must=base) if base else None
        hits: list[Hit] = []
        seen: set = set()

        def exact(field_: str, values: list[str], label: str) -> None:
            if not values:
                return
            pts, _ = self.client.scroll(
                self.collection, limit=k, with_payload=True,
                scroll_filter=models.Filter(must=[*base, models.FieldCondition(
                    key=field_, match=models.MatchAny(any=values))]))
            for p in pts:
                if p.id not in seen:
                    seen.add(p.id)
                    hits.append(Hit(p.payload["id"], 1.0, label, p.payload))

        exact("all_ids", sorted({canonical_id(m) for m in ID_PATTERN.findall(query)}), "exact-id")
        exact("symbols", list(symbols or []), "exact-symbol")

        if len(hits) < k:
            si, sv = self.embedder.sparse_query(query)
            res = self.client.query_points(
                self.collection,
                prefetch=[
                    models.Prefetch(query=models.SparseVector(indices=si, values=sv),
                                    using=SPARSE, limit=k * 5, filter=flt),
                    models.Prefetch(query=self.embedder.dense_query(query), using=DENSE,
                                    limit=k * 5, filter=flt),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=k + len(hits), with_payload=True)
            for p in res.points:
                if p.id not in seen and len(hits) < k:
                    seen.add(p.id)
                    hits.append(Hit(p.payload["id"], float(p.score), "hybrid", p.payload))
        return hits[:k]
