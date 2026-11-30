"""VersionedCorpus: versioned documents, paragraph diffs, change-aware search.

Storage is one SQLite database (WAL mode):

- ``contents``: one row per distinct paragraph text (keyed by content hash),
  with its embedding. Text shared across versions or documents is stored and
  embedded once.
- ``versions`` / ``paragraphs``: which paragraphs make up each document version.
- ``changes``: each version's paragraphs matched against the previous version
  (new / modified / unchanged / removed).
- ``facts``: knowledge-graph triples extracted per content hash.
- ``cache`` / ``cache_sources``: LLM answers and the paragraphs they cited.

Ingest protocol (crash-safe):

1. In one transaction, record the version as ``pending`` with its paragraphs.
2. Embed and extract only the texts that don't have results yet, committing
   each batch. These are the slow, paid calls, so they run outside any long
   transaction and are never repeated after a crash.
3. In one transaction, store the diff, invalidate cached answers that cited
   removed or edited paragraphs, and flip the version to ``committed``.

Reads only see committed versions, so a half-ingested version is never visible.
On open, pending versions are rolled forward (the default) or rolled back.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any, Protocol

import numpy as np

from . import text as T
from .cache import AnswerCache
from .context import DEFAULT_INSTRUCTIONS, Context, build_context, build_prompt
from .diff import Para, match_paragraphs
from .types import (
    Change,
    DiffResult,
    Fact,
    FactTimeline,
    Hit,
    IngestResult,
    LineageStep,
    PassageHistory,
    Source,
)


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


Extractor = Callable[[str], Iterable[tuple[str, str, str]]]


class DeltaRagError(Exception):
    pass


class VersionExistsError(DeltaRagError):
    """The version is already committed with different content. Versions are immutable."""


class UnknownVersionError(DeltaRagError):
    pass


_SCHEMA = """
CREATE TABLE IF NOT EXISTS contents (
    hash TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    embedding BLOB,
    dim INTEGER,
    extracted INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS versions (
    doc_id TEXT NOT NULL,
    version TEXT NOT NULL,
    seq INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'committed')),
    metadata TEXT,
    embedded INTEGER NOT NULL DEFAULT 0,
    extracted INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    committed_at REAL,
    PRIMARY KEY (doc_id, version),
    UNIQUE (doc_id, seq)
);
CREATE TABLE IF NOT EXISTS paragraphs (
    doc_id TEXT NOT NULL,
    version TEXT NOT NULL,
    pos INTEGER NOT NULL,
    hash TEXT NOT NULL,
    PRIMARY KEY (doc_id, version, pos)
);
CREATE INDEX IF NOT EXISTS paragraphs_by_hash ON paragraphs (hash);
CREATE TABLE IF NOT EXISTS changes (
    doc_id TEXT NOT NULL,
    version TEXT NOT NULL,
    status TEXT NOT NULL,
    new_pos INTEGER,
    old_pos INTEGER,
    similarity REAL
);
CREATE INDEX IF NOT EXISTS changes_by_version ON changes (doc_id, version, new_pos);
CREATE INDEX IF NOT EXISTS changes_by_old ON changes (doc_id, version, old_pos);
CREATE TABLE IF NOT EXISTS facts (
    hash TEXT NOT NULL,
    subject TEXT NOT NULL,
    relation TEXT NOT NULL,
    object TEXT NOT NULL,
    UNIQUE (hash, subject, relation, object)
);
CREATE INDEX IF NOT EXISTS facts_by_subject ON facts (subject);
CREATE TABLE IF NOT EXISTS cache (
    key TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    response TEXT NOT NULL,
    created_at REAL NOT NULL,
    hits INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS cache_sources (
    key TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    hash TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS cache_sources_by_hash ON cache_sources (doc_id, hash);
CREATE INDEX IF NOT EXISTS cache_sources_by_key ON cache_sources (key);
CREATE TABLE IF NOT EXISTS stats (
    name TEXT PRIMARY KEY,
    value INTEGER NOT NULL
);
"""

_STAT_NAMES = (
    "paragraphs_ingested",
    "texts_embedded",
    "texts_extracted",
    "cache_hits",
    "cache_misses",
    "cache_invalidated",
)


def _vkey(version: Any) -> str:
    if isinstance(version, bool) or not isinstance(version, (int, str)):
        raise TypeError("version must be an int or a str")
    return json.dumps(version)


def _vval(key: str) -> Any:
    return json.loads(key)


def _normalize_entity(s: str) -> str:
    return T.normalize(s).casefold()


def _chunks(seq: Sequence, n: int) -> Iterator[Sequence]:
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


class VersionedCorpus:
    """A collection of documents, each with an ordered series of immutable versions.

    Versions of a document must be ingested in order (oldest first). Each new
    version is diffed against the previous committed one.

    Args:
        path: SQLite file path, or ":memory:".
        embedder: any object with ``embed_documents`` and ``embed_query``
            (for example a LangChain ``Embeddings``).
        extractor: optional function ``text -> iterable of (subject, relation, object)``,
            for example an LLM call. It runs once per distinct paragraph text.
        similarity_threshold: word-set Jaccard similarity at or above which an
            edited paragraph counts as "modified" rather than removed plus new.
        batch_size: texts per embedder call.
        backend: vector search backend. "numpy" (default) keeps float32 vectors
            in memory and scores exactly. "int8" uses the C++ extension: vectors
            are held as int8 (about 4x less memory), the best
            ``k * int8_oversample`` candidates are found by approximate score and
            then rescored exactly with the stored float vectors. "auto" picks
            "int8" when the extension is built.
        recover: what to do with versions left pending by a crash:
            "forward" (finish them), "back" (discard them) or "none".
    """

    def __init__(
        self,
        path: str = ":memory:",
        *,
        embedder: Embedder,
        extractor: Extractor | None = None,
        similarity_threshold: float = 0.8,
        batch_size: int = 64,
        recover: str = "forward",
        backend: str = "numpy",
        int8_oversample: int = 4,
    ) -> None:
        if recover not in ("forward", "back", "none"):
            raise ValueError("recover must be 'forward', 'back' or 'none'")
        if backend not in ("numpy", "int8", "auto"):
            raise ValueError("backend must be 'numpy', 'int8' or 'auto'")
        if backend in ("int8", "auto"):
            try:
                from ._int8 import Int8Index  # noqa: F401
            except ImportError:
                if backend == "int8":
                    raise ImportError(
                        "the int8 backend needs the compiled C++ extension; reinstall with a C++ compiler"
                    ) from None
                backend = "numpy"
            else:
                backend = "int8"
        self.backend = backend
        self.int8_oversample = max(1, int8_oversample)
        self._int8 = None
        self._int8_rows: dict[str, int] = {}
        self.path = path
        self.embedder = embedder
        self.extractor = extractor
        self.similarity_threshold = similarity_threshold
        self.batch_size = batch_size
        self._lock = threading.RLock()  # guards the connection; never held during embedder/extractor calls
        self._doc_locks: dict[str, threading.Lock] = {}
        self._db = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.executescript(_SCHEMA)
        self._matrix: np.ndarray | None = None
        self._matrix_index: dict[str, int] = {}
        self._matrix_dirty = True
        self._candidate_cache: OrderedDict = OrderedDict()
        # Test hook: called with a stage name during ingest ("after_pending",
        # "after_embed_batch", "after_extract", "before_commit").
        self._fault_hook: Callable[[str], None] | None = None
        if recover == "forward":
            self.recover()
        elif recover == "back":
            self.rollback_pending()

    # ------------------------------------------------------------------ basics

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def __enter__(self) -> VersionedCorpus:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield self._db
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        self._db.execute("COMMIT")

    def _bump(self, db: sqlite3.Connection, name: str, n: int) -> None:
        if n:
            db.execute(
                "INSERT INTO stats(name, value) VALUES (?, ?) "
                "ON CONFLICT(name) DO UPDATE SET value = value + excluded.value",
                (name, n),
            )

    def _hook(self, stage: str) -> None:
        if self._fault_hook is not None:
            self._fault_hook(stage)

    def stats(self) -> dict[str, int]:
        """Counters since the database was created, plus current sizes."""
        with self._lock:
            out = {name: 0 for name in _STAT_NAMES}
            out.update(dict(self._db.execute("SELECT name, value FROM stats")))
            out["distinct_texts"] = self._db.execute("SELECT COUNT(*) FROM contents").fetchone()[0]
            out["stored_paragraphs"] = self._db.execute("SELECT COUNT(*) FROM paragraphs").fetchone()[0]
            out["committed_versions"] = self._db.execute(
                "SELECT COUNT(*) FROM versions WHERE status = 'committed'"
            ).fetchone()[0]
            out["pending_versions"] = self._db.execute(
                "SELECT COUNT(*) FROM versions WHERE status = 'pending'"
            ).fetchone()[0]
            out["cached_answers"] = self._db.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
            if self.backend == "int8":
                out["index_bytes"] = self._int8.memory_bytes if self._int8 is not None else 0
            else:
                out["index_bytes"] = (self._matrix.nbytes if self._matrix is not None else 0) + sum(
                    sub.nbytes for _, sub in self._candidate_cache.values()
                )
            return out

    def documents(self) -> list[str]:
        with self._lock:
            rows = self._db.execute(
                "SELECT DISTINCT doc_id FROM versions WHERE status = 'committed' ORDER BY doc_id"
            )
            return [r[0] for r in rows]

    def versions(self, doc_id: str) -> list[Any]:
        """Committed versions of a document, oldest first."""
        return [_vval(k) for k in self._committed_keys(doc_id)]

    def latest_version(self, doc_id: str) -> Any:
        keys = self._committed_keys(doc_id)
        if not keys:
            raise UnknownVersionError(f"no committed versions for {doc_id!r}")
        return _vval(keys[-1])

    def _committed_keys(self, doc_id: str) -> list[str]:
        with self._lock:
            rows = self._db.execute(
                "SELECT version FROM versions WHERE doc_id = ? AND status = 'committed' ORDER BY seq",
                (doc_id,),
            )
            return [r[0] for r in rows]

    def _require_committed(self, doc_id: str, version: Any) -> str:
        key = _vkey(version)
        row = self._db.execute(
            "SELECT status FROM versions WHERE doc_id = ? AND version = ?", (doc_id, key)
        ).fetchone()
        if row is None or row[0] != "committed":
            raise UnknownVersionError(f"{doc_id!r} has no committed version {version!r}")
        return key

    def _paras(self, doc_id: str, key: str) -> list[Para]:
        rows = self._db.execute(
            "SELECT p.pos, p.hash, c.text FROM paragraphs p JOIN contents c ON c.hash = p.hash "
            "WHERE p.doc_id = ? AND p.version = ? ORDER BY p.pos",
            (doc_id, key),
        )
        return [Para(pos, h, t) for pos, h, t in rows]

    def text(self, doc_id: str, version: Any | None = None) -> str:
        """The stored (normalized) text of a version, paragraphs separated by blank lines."""
        with self._lock:
            key = _vkey(self.latest_version(doc_id) if version is None else version)
            self._require_committed(doc_id, _vval(key))
            return "\n\n".join(p.text for p in self._paras(doc_id, key))

    # ------------------------------------------------------------------ ingest

    def _doc_lock(self, doc_id: str) -> threading.Lock:
        with self._lock:
            lock = self._doc_locks.get(doc_id)
            if lock is None:
                lock = self._doc_locks[doc_id] = threading.Lock()
            return lock

    def ingest(
        self,
        doc_id: str,
        version: Any,
        content: str | Sequence[str],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> IngestResult:
        """Adds a new version of a document.

        ``content`` is either one string (split into paragraphs on blank lines)
        or a list of paragraphs. Re-ingesting a committed version with the same
        content is a no-op; with different content it raises VersionExistsError.

        Thread-safe. Ingests of the same document run one at a time; different
        documents can be ingested in parallel. Searches don't wait for embedding
        or extraction calls, and only see committed versions.
        """
        paras = T.split_paragraphs(content)
        hashes = [T.content_hash(p) for p in paras]
        key = _vkey(version)
        with self._doc_lock(doc_id):
            with self._lock:
                row = self._db.execute(
                    "SELECT status FROM versions WHERE doc_id = ? AND version = ?", (doc_id, key)
                ).fetchone()
                stored = [
                    r[0]
                    for r in self._db.execute(
                        "SELECT hash FROM paragraphs WHERE doc_id = ? AND version = ? ORDER BY pos",
                        (doc_id, key),
                    )
                ]
            if row is not None:
                if stored == hashes:
                    if row[0] == "committed":
                        return IngestResult(doc_id, version, len(paras), 0, 0, skipped=True)
                    return self._finish(doc_id, key)  # resume an interrupted ingest
                if row[0] == "committed":
                    raise VersionExistsError(
                        f"{doc_id!r} version {version!r} is already committed with different content"
                    )
                self._discard(doc_id, key)  # pending with different content: start over

            with self._lock:
                earlier = self._db.execute(
                    "SELECT version FROM versions WHERE doc_id = ? AND status = 'pending' ORDER BY seq",
                    (doc_id,),
                ).fetchall()
            for (pending_key,) in earlier:
                self._finish(doc_id, pending_key)

            with self._lock, self._tx() as db:
                seq = db.execute(
                    "SELECT COALESCE(MAX(seq), 0) + 1 FROM versions WHERE doc_id = ?", (doc_id,)
                ).fetchone()[0]
                db.execute(
                    "INSERT INTO versions(doc_id, version, seq, status, metadata, created_at) "
                    "VALUES (?, ?, ?, 'pending', ?, ?)",
                    (doc_id, key, seq, json.dumps(metadata) if metadata else None, time.time()),
                )
                db.executemany(
                    "INSERT INTO paragraphs(doc_id, version, pos, hash) VALUES (?, ?, ?, ?)",
                    [(doc_id, key, i, h) for i, h in enumerate(hashes)],
                )
                db.executemany(
                    "INSERT OR IGNORE INTO contents(hash, text) VALUES (?, ?)",
                    list(zip(hashes, paras)),
                )
            self._hook("after_pending")
            return self._finish(doc_id, key)

    def _finish(self, doc_id: str, key: str) -> IngestResult:
        """Embeds, extracts, diffs and commits a pending version. Safe to call repeatedly.

        The caller holds the document's ingest lock. The corpus lock is taken only
        around database work, never around embedder or extractor calls.
        """
        with self._lock:
            seq = self._db.execute(
                "SELECT seq FROM versions WHERE doc_id = ? AND version = ?", (doc_id, key)
            ).fetchone()[0]
            todo = self._db.execute(
                "SELECT DISTINCT c.hash, c.text FROM paragraphs p JOIN contents c ON c.hash = p.hash "
                "WHERE p.doc_id = ? AND p.version = ? AND c.embedding IS NULL ORDER BY c.hash",
                (doc_id, key),
            ).fetchall()
        for batch in _chunks(todo, self.batch_size):
            vectors = np.asarray(self.embedder.embed_documents([t for _, t in batch]), dtype=np.float32)
            if vectors.ndim != 2 or vectors.shape[0] != len(batch):
                raise DeltaRagError("embedder returned the wrong number of vectors")
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.where(norms == 0, 1.0, norms)
            with self._lock:
                dim = self._db.execute(
                    "SELECT dim FROM contents WHERE dim IS NOT NULL LIMIT 1"
                ).fetchone()
                if dim is not None and dim[0] != vectors.shape[1]:
                    raise DeltaRagError(
                        f"embedding dimension changed from {dim[0]} to {vectors.shape[1]}"
                    )
                with self._tx() as db:
                    db.executemany(
                        "UPDATE contents SET embedding = ?, dim = ? WHERE hash = ? AND embedding IS NULL",
                        [(v.tobytes(), vectors.shape[1], h) for (h, _), v in zip(batch, vectors)],
                    )
                    db.execute(
                        "UPDATE versions SET embedded = embedded + ? WHERE doc_id = ? AND version = ?",
                        (len(batch), doc_id, key),
                    )
                    self._bump(db, "texts_embedded", len(batch))
                self._matrix_dirty = True
            self._hook("after_embed_batch")

        if self.extractor is not None:
            with self._lock:
                todo = self._db.execute(
                    "SELECT DISTINCT c.hash, c.text FROM paragraphs p JOIN contents c ON c.hash = p.hash "
                    "WHERE p.doc_id = ? AND p.version = ? AND c.extracted = 0 ORDER BY c.hash",
                    (doc_id, key),
                ).fetchall()
            for h, t in todo:
                triples = [
                    (h, _normalize_entity(s), _normalize_entity(r), _normalize_entity(o))
                    for s, r, o in self.extractor(t)
                ]
                with self._lock, self._tx() as db:
                    db.executemany(
                        "INSERT OR IGNORE INTO facts(hash, subject, relation, object) VALUES (?, ?, ?, ?)",
                        triples,
                    )
                    db.execute("UPDATE contents SET extracted = 1 WHERE hash = ?", (h,))
                    db.execute(
                        "UPDATE versions SET extracted = extracted + 1 WHERE doc_id = ? AND version = ?",
                        (doc_id, key),
                    )
                    self._bump(db, "texts_extracted", 1)
            self._hook("after_extract")

        with self._lock:
            prev = self._db.execute(
                "SELECT version FROM versions WHERE doc_id = ? AND status = 'committed' AND seq < ? "
                "ORDER BY seq DESC LIMIT 1",
                (doc_id, seq),
            ).fetchone()
            new_paras = self._paras(doc_id, key)
            old_paras = self._paras(doc_id, prev[0]) if prev else []
        matches = match_paragraphs(old_paras, new_paras, self.similarity_threshold)
        new_hashes = {p.hash for p in new_paras}
        old_hash_at = {p.position: p.hash for p in old_paras}
        gone = sorted(
            {old_hash_at[m.old_position] for m in matches if m.status in ("removed", "modified")}
            - new_hashes
        )
        summary = {"new": 0, "modified": 0, "removed": 0, "unchanged": 0}
        for m in matches:
            summary[m.status] += 1

        self._hook("before_commit")
        with self._lock:
            with self._tx() as db:
                db.execute("DELETE FROM changes WHERE doc_id = ? AND version = ?", (doc_id, key))
                db.executemany(
                    "INSERT INTO changes(doc_id, version, status, new_pos, old_pos, similarity) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    [(doc_id, key, m.status, m.new_position, m.old_position, m.similarity) for m in matches],
                )
                invalidated = 0
                for part in _chunks(gone, 500):
                    marks = ",".join("?" * len(part))
                    keys = [
                        r[0]
                        for r in db.execute(
                            f"SELECT DISTINCT key FROM cache_sources WHERE doc_id = ? AND hash IN ({marks})",
                            (doc_id, *part),
                        )
                    ]
                    for kpart in _chunks(keys, 500):
                        kmarks = ",".join("?" * len(kpart))
                        db.execute(f"DELETE FROM cache WHERE key IN ({kmarks})", tuple(kpart))
                        db.execute(f"DELETE FROM cache_sources WHERE key IN ({kmarks})", tuple(kpart))
                    invalidated += len(keys)
                self._bump(db, "cache_invalidated", invalidated)
                self._bump(db, "paragraphs_ingested", len(new_paras))
                db.execute(
                    "UPDATE versions SET status = 'committed', committed_at = ? WHERE doc_id = ? AND version = ?",
                    (time.time(), doc_id, key),
                )
            self._candidate_cache.clear()
            embedded, extracted = self._db.execute(
                "SELECT embedded, extracted FROM versions WHERE doc_id = ? AND version = ?", (doc_id, key)
            ).fetchone()
        return IngestResult(doc_id, _vval(key), len(new_paras), embedded, extracted, summary)

    def _discard(self, doc_id: str, key: str) -> None:
        """Deletes a pending version. Shared contents and their embeddings are kept for reuse."""
        with self._lock, self._tx() as db:
            db.execute("DELETE FROM paragraphs WHERE doc_id = ? AND version = ?", (doc_id, key))
            db.execute("DELETE FROM changes WHERE doc_id = ? AND version = ?", (doc_id, key))
            db.execute(
                "DELETE FROM versions WHERE doc_id = ? AND version = ? AND status = 'pending'",
                (doc_id, key),
            )

    def pending(self) -> list[tuple[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT doc_id, version FROM versions WHERE status = 'pending' ORDER BY doc_id, seq"
            )
            return [(d, _vval(k)) for d, k in rows]

    def recover(self) -> list[IngestResult]:
        """Finishes every version left pending by a crash. Already-embedded texts are not re-embedded."""
        results = []
        for d, v in self.pending():
            with self._doc_lock(d):
                with self._lock:
                    row = self._db.execute(
                        "SELECT status FROM versions WHERE doc_id = ? AND version = ?", (d, _vkey(v))
                    ).fetchone()
                if row is not None and row[0] == "pending":
                    results.append(self._finish(d, _vkey(v)))
        return results

    def rollback_pending(self) -> int:
        """Discards every pending version instead of finishing it."""
        items = self.pending()
        for d, v in items:
            with self._doc_lock(d):
                self._discard(d, _vkey(v))
        return len(items)

    # ------------------------------------------------------------------ search

    def _load_matrix(self) -> tuple[np.ndarray, dict[str, int]]:
        if self._matrix_dirty or self._matrix is None:
            rows = self._db.execute(
                "SELECT hash, embedding FROM contents WHERE embedding IS NOT NULL ORDER BY hash"
            ).fetchall()
            if rows:
                self._matrix = np.vstack([np.frombuffer(b, dtype=np.float32) for _, b in rows])
            else:
                self._matrix = np.zeros((0, 0), dtype=np.float32)
            self._matrix_index = {h: i for i, (h, _) in enumerate(rows)}
            self._matrix_dirty = False
        return self._matrix, self._matrix_index

    def _load_int8(self):
        """Appends newly embedded texts to the int8 index (embeddings are never deleted)."""
        if self._matrix_dirty or self._int8 is None:
            from ._int8 import Int8Index

            new = [
                h
                for (h,) in self._db.execute("SELECT hash FROM contents WHERE embedding IS NOT NULL")
                if h not in self._int8_rows
            ]
            new.sort()
            if new:
                vectors = self._float_vectors(new)
                if self._int8 is None:
                    self._int8 = Int8Index(vectors.shape[1])
                first = self._int8.add(vectors)
                for i, h in enumerate(new):
                    self._int8_rows[h] = first + i
            self._matrix_dirty = False
        return self._int8, self._int8_rows

    def _float_vectors(self, hashes: Sequence[str]) -> np.ndarray:
        """Exact float vectors from the database, in the order given."""
        blobs: dict[str, bytes] = {}
        for part in _chunks(list(hashes), 500):
            marks = ",".join("?" * len(part))
            blobs.update(
                self._db.execute(f"SELECT hash, embedding FROM contents WHERE hash IN ({marks})", tuple(part))
            )
        if not hashes:
            return np.zeros((0, 0), dtype=np.float32)
        return np.vstack([np.frombuffer(blobs[h], dtype=np.float32) for h in hashes])

    def _scope(
        self,
        doc_ids: Sequence[str] | None,
        version: Any | None,
        all_versions: bool,
        *,
        hashes: Sequence[str] | None = None,
    ) -> list[tuple[str, str, int, str, str | None]]:
        """(doc_id, version key, position, hash, change status) for paragraphs in scope."""
        latest_only = version is None and not all_versions
        if latest_only and hashes is not None:
            # A few hashes: look them up by index and keep latest versions in Python.
            # Joining the "latest" CTE here makes SQLite scan far more rows.
            latest = dict(
                self._db.execute(
                    "SELECT doc_id, version FROM versions v WHERE status = 'committed' AND seq = "
                    "(SELECT MAX(seq) FROM versions v2 WHERE v2.doc_id = v.doc_id AND v2.status = 'committed')"
                )
            )
            rows = self._scope(doc_ids, None, True, hashes=hashes)
            return [r for r in rows if latest.get(r[0]) == r[1]]
        sql, args = self._scope_sql(
            "p.doc_id, p.version, p.pos, p.hash, ch.status",
            doc_ids,
            version,
            all_versions,
            hashes,
            join="LEFT JOIN changes ch ON ch.doc_id = p.doc_id AND ch.version = p.version AND ch.new_pos = p.pos",
        )
        return self._db.execute(sql + " ORDER BY p.doc_id, v.seq, p.pos", args).fetchall()

    def _scope_sql(
        self,
        columns: str,
        doc_ids: Sequence[str] | None,
        version: Any | None,
        all_versions: bool,
        hashes: Sequence[str] | None = None,
        join: str = "",
    ) -> tuple[str, list[Any]]:
        sql = f"SELECT {columns} FROM paragraphs p JOIN versions v ON v.doc_id = p.doc_id AND v.version = p.version"
        args: list[Any] = []
        if version is None and not all_versions:
            sql = (
                "WITH latest AS (SELECT doc_id, MAX(seq) AS seq FROM versions "
                "WHERE status = 'committed' GROUP BY doc_id) "
                + sql
                + " JOIN latest l ON l.doc_id = v.doc_id AND l.seq = v.seq"
            )
        if join:
            sql += " " + join
        sql += " WHERE v.status = 'committed'"
        if version is not None:
            sql += " AND p.version = ?"
            args.append(_vkey(version))
        if doc_ids is not None:
            doc_ids = list(doc_ids)
            sql += f" AND p.doc_id IN ({','.join('?' * len(doc_ids))})" if doc_ids else " AND 0"
            args.extend(doc_ids)
        if hashes is not None:
            hashes = list(hashes)
            sql += f" AND p.hash IN ({','.join('?' * len(hashes))})" if hashes else " AND 0"
            args.extend(hashes)
        return sql, args

    def _candidates(
        self, doc_ids: Sequence[str] | None, version: Any | None, all_versions: bool
    ) -> tuple[list[str], np.ndarray]:
        """Distinct hashes in scope and their embedding rows, cached until the next write."""
        key = (tuple(doc_ids) if doc_ids is not None else None, version, all_versions)
        hit = self._candidate_cache.get(key)
        if hit is not None and not self._matrix_dirty:
            self._candidate_cache.move_to_end(key)
            return hit
        if self.backend == "int8":
            _, index = self._load_int8()
        else:
            matrix, index = self._load_matrix()
        sql, args = self._scope_sql("DISTINCT p.hash", doc_ids, version, all_versions)
        hashes = [h for (h,) in self._db.execute(sql + " ORDER BY p.hash", args) if h in index]
        if self.backend == "int8":
            sub = np.asarray([index[h] for h in hashes], dtype=np.int64)  # row numbers, not a copy
        elif hashes:
            sub = matrix[[index[h] for h in hashes]]
        else:
            sub = np.zeros((0, 0), dtype=np.float32)
        self._candidate_cache[key] = (hashes, sub)
        while len(self._candidate_cache) > 16:
            self._candidate_cache.popitem(last=False)
        return hashes, sub

    def _embed_query(self, query: str) -> np.ndarray:
        q = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        norm = np.linalg.norm(q)
        return q / norm if norm else q

    def _score(self, q: np.ndarray, hashes: Sequence[str]) -> np.ndarray:
        if self.backend == "int8":
            return self._float_vectors(hashes) @ q if hashes else np.zeros(0, dtype=np.float32)
        matrix, index = self._load_matrix()
        if not hashes or matrix.size == 0:
            return np.zeros(len(hashes), dtype=np.float32)
        return matrix[[index[h] for h in hashes]] @ q

    def search(
        self,
        query: str,
        k: int = 5,
        *,
        doc_ids: Sequence[str] | None = None,
        version: Any | None = None,
        all_versions: bool = False,
        min_score: float | None = None,
    ) -> list[Hit]:
        """Vector search over the latest version of each document (by default).

        Args:
            version: search only this version label in each document.
            all_versions: search every committed version.
            min_score: drop hits with cosine similarity below this.

        Identical text appearing in several documents or versions is scored once
        and returned once, with all of its sources.
        """
        q = self._embed_query(query)  # may be a network call: done outside the lock
        with self._lock:
            hashes, sub = self._candidates(doc_ids, version, all_versions)
            if not hashes or k <= 0:
                return []
            if self.backend == "int8":
                # Approximate int8 scores pick candidates; exact float scores rank them.
                n = min(len(hashes), k * self.int8_oversample)
                idx, _ = self._int8.search(q, sub, n)
                cand = [hashes[i] for i in idx.tolist()]
                exact = self._float_vectors(cand) @ q
                ranked = sorted(zip(cand, exact.tolist()), key=lambda t: (-t[1], t[0]))[:k]
            else:
                scores = sub @ q
                if len(hashes) > k:
                    top = np.argpartition(-scores, k - 1)[:k]
                else:
                    top = np.arange(len(hashes))
                ranked = sorted(
                    ((hashes[i], float(scores[i])) for i in top.tolist()), key=lambda t: (-t[1], t[0])
                )
            if min_score is not None:
                ranked = [(h, sc) for h, sc in ranked if sc >= min_score]
            top_hashes = [h for h, _ in ranked]
            sources: dict[str, list[Source]] = defaultdict(list)
            for d, vk, pos, h, status in self._scope(doc_ids, version, all_versions, hashes=top_hashes):
                sources[h].append(Source(d, _vval(vk), pos, status))
            texts = self._texts(top_hashes)
            return [Hit(h, texts[h], sc, sources[h]) for h, sc in ranked]

    def _texts(self, hashes: Sequence[str]) -> dict[str, str]:
        out: dict[str, str] = {}
        for part in _chunks(list(hashes), 500):
            marks = ",".join("?" * len(part))
            out.update(self._db.execute(f"SELECT hash, text FROM contents WHERE hash IN ({marks})", tuple(part)))
        return out

    # ------------------------------------------------------------------ diffs

    def diff(self, doc_id: str, old_version: Any, new_version: Any | None = None) -> DiffResult:
        """Paragraph-level diff between two committed versions (new defaults to the latest)."""
        with self._lock:
            if new_version is None:
                new_version = self.latest_version(doc_id)
            old_key = self._require_committed(doc_id, old_version)
            new_key = self._require_committed(doc_id, new_version)
            old = self._paras(doc_id, old_key)
            new = self._paras(doc_id, new_key)
            old_at = {p.position: p for p in old}
            new_at = {p.position: p for p in new}
            changes = []
            for m in match_paragraphs(old, new, self.similarity_threshold):
                n = new_at.get(m.new_position) if m.new_position is not None else None
                o = old_at.get(m.old_position) if m.old_position is not None else None
                changes.append(
                    Change(
                        status=m.status,
                        hash=n.hash if n else (o.hash if o else None),
                        text=n.text if n else None,
                        position=m.new_position,
                        old_text=o.text if o and m.status != "unchanged" else None,
                        old_position=m.old_position,
                        similarity=m.similarity,
                    )
                )
            return DiffResult(doc_id, old_version, new_version, changes)

    def new_since(
        self,
        doc_id: str,
        since: Any,
        query: str | None = None,
        *,
        k: int | None = None,
        version: Any | None = None,
        include_modified: bool = True,
    ) -> list[Change]:
        """Paragraphs in ``version`` (default: latest) that were not in ``since``.

        Each change records ``first_seen``: the earliest version after ``since``
        that contains that exact text. With a query, results are ranked by
        similarity to it; otherwise they are in document order.
        """
        q = self._embed_query(query) if query is not None else None
        with self._lock:
            d = self.diff(doc_id, since, version)
            wanted = {"new", "modified"} if include_modified else {"new"}
            out = [c for c in d.changes if c.status in wanted]
            keys = self._committed_keys(doc_id)
            since_i = keys.index(_vkey(since))
            target_i = keys.index(_vkey(d.new_version))
            window = keys[since_i + 1 : target_i + 1]
            first: dict[str, str] = {}
            for vk in window:
                for (h,) in self._db.execute(
                    "SELECT hash FROM paragraphs WHERE doc_id = ? AND version = ?", (doc_id, vk)
                ):
                    first.setdefault(h, vk)
            for c in out:
                if c.hash in first:
                    c.first_seen = _vval(first[c.hash])
            if q is not None and out:
                scores = self._score(q, [c.hash for c in out])
                for c, s in zip(out, scores):
                    c.score = float(s)
                out.sort(key=lambda c: (-(c.score or 0.0), c.position or 0))
            return out[:k] if k is not None else out

    def lineage(self, doc_id: str, version: Any, position: int) -> list[LineageStep]:
        """Follows one paragraph backwards and forwards through every committed version."""
        with self._lock:
            keys = self._committed_keys(doc_id)
            key = self._require_committed(doc_id, version)
            i = keys.index(key)

            def step(vk: str, pos: int) -> LineageStep:
                row = self._db.execute(
                    "SELECT status FROM changes WHERE doc_id = ? AND version = ? AND new_pos = ?",
                    (doc_id, vk, pos),
                ).fetchone()
                text = self._db.execute(
                    "SELECT c.text FROM paragraphs p JOIN contents c ON c.hash = p.hash "
                    "WHERE p.doc_id = ? AND p.version = ? AND p.pos = ?",
                    (doc_id, vk, pos),
                ).fetchone()
                return LineageStep(_vval(vk), pos, row[0] if row else "new", text[0] if text else None)

            steps = [step(key, position)]
            pos = position
            for j in range(i, 0, -1):
                row = self._db.execute(
                    "SELECT old_pos FROM changes WHERE doc_id = ? AND version = ? AND new_pos = ? "
                    "AND status IN ('unchanged', 'modified')",
                    (doc_id, keys[j], pos),
                ).fetchone()
                if row is None:
                    break
                pos = row[0]
                steps.insert(0, step(keys[j - 1], pos))
            pos = position
            for j in range(i + 1, len(keys)):
                row = self._db.execute(
                    "SELECT new_pos FROM changes WHERE doc_id = ? AND version = ? AND old_pos = ? "
                    "AND status IN ('unchanged', 'modified')",
                    (doc_id, keys[j], pos),
                ).fetchone()
                if row is None:
                    steps.append(LineageStep(_vval(keys[j]), None, "removed", None))
                    break
                pos = row[0]
                steps.append(step(keys[j], pos))
            return steps

    def history(
        self,
        passage: str,
        *,
        doc_ids: Sequence[str] | None = None,
        min_score: float = 0.8,
    ) -> list[PassageHistory]:
        """When did this passage first appear, how was it edited, and is it still there?

        Lookup order: the exact paragraph (by hash), then paragraphs that contain
        the passage as an exact quote, then the most similar stored paragraph in
        any version if its similarity is at least ``min_score``. Returns one
        history per document, starting from the passage's earliest appearance.
        """
        quote = T.normalize(passage)
        with self._lock:
            locs = self._locations([T.content_hash(quote)], doc_ids)
            if not locs and quote:
                containing = [
                    h for (h,) in self._db.execute("SELECT hash FROM contents WHERE instr(text, ?) > 0", (quote,))
                ]
                locs = self._locations(containing, doc_ids)
        if not locs:
            hits = self.search(passage, 1, doc_ids=doc_ids, all_versions=True, min_score=min_score)
            if not hits:
                return []
            with self._lock:
                locs = self._locations([hits[0].hash], doc_ids)
        with self._lock:
            out = []
            seen_docs: set[str] = set()
            for d, vk, pos, h in locs:  # ordered by doc, then version order, then position
                if d in seen_docs:
                    continue
                seen_docs.add(d)
                steps = self.lineage(d, _vval(vk), pos)
                latest = self._committed_keys(d)[-1]
                in_latest = steps[-1].status != "removed" and _vkey(steps[-1].version) == latest
                out.append(PassageHistory(d, h, steps, in_latest))
            return out

    def _locations(
        self, hashes: Sequence[str], doc_ids: Sequence[str] | None
    ) -> list[tuple[str, str, int, str]]:
        if not hashes:
            return []
        sql, args = self._scope_sql("p.doc_id, p.version, p.pos, p.hash", doc_ids, None, True, hashes)
        return self._db.execute(sql + " ORDER BY p.doc_id, v.seq, p.pos", args).fetchall()

    # ------------------------------------------------------------------ facts

    def facts(
        self,
        *,
        subject: str | None = None,
        relation: str | None = None,
        object: str | None = None,
        doc_ids: Sequence[str] | None = None,
        version: Any | None = None,
    ) -> list[Fact]:
        """Knowledge-graph facts present in the latest version of each document (by default)."""
        with self._lock:
            rows = self._scope(doc_ids, version, all_versions=False)
            by_hash: dict[str, list[Source]] = defaultdict(list)
            for d, vk, pos, h, status in rows:
                by_hash[h].append(Source(d, _vval(vk), pos, status))
            filters = []
            args: list[Any] = []
            for col, val in (("subject", subject), ("relation", relation), ("object", object)):
                if val is not None:
                    filters.append(f"{col} = ?")
                    args.append(_normalize_entity(val))
            where = (" AND " + " AND ".join(filters)) if filters else ""
            grouped: dict[tuple[str, str, str], list[Source]] = defaultdict(list)
            for part in _chunks(sorted(by_hash), 500):
                marks = ",".join("?" * len(part))
                for h, s, r, o in self._db.execute(
                    f"SELECT hash, subject, relation, object FROM facts WHERE hash IN ({marks}){where}",
                    (*part, *args),
                ):
                    grouped[(s, r, o)].extend(by_hash[h])
            return [Fact(s, r, o, srcs) for (s, r, o), srcs in sorted(grouped.items())]

    def fact_timeline(self, doc_id: str, *, subject: str | None = None) -> list[FactTimeline]:
        """For each fact ever seen in a document: first and last version it appears in."""
        with self._lock:
            keys = self._committed_keys(doc_id)
            spans: dict[tuple[str, str, str], list[str]] = {}
            for vk in keys:
                sql = (
                    "SELECT DISTINCT f.subject, f.relation, f.object FROM paragraphs p "
                    "JOIN facts f ON f.hash = p.hash WHERE p.doc_id = ? AND p.version = ?"
                )
                args: list[Any] = [doc_id, vk]
                if subject is not None:
                    sql += " AND f.subject = ?"
                    args.append(_normalize_entity(subject))
                for triple in self._db.execute(sql, args):
                    span = spans.setdefault(tuple(triple), [vk, vk])
                    span[1] = vk
            latest = keys[-1] if keys else None
            out = [
                FactTimeline(doc_id, s, r, o, _vval(a), _vval(b), b == latest)
                for (s, r, o), (a, b) in spans.items()
            ]
            out.sort(key=lambda f: (keys.index(_vkey(f.first_seen)), f.subject, f.relation, f.object))
            return out

    # ------------------------------------------------------------------ answers

    @property
    def cache(self) -> AnswerCache:
        return AnswerCache(self)

    def answer(
        self,
        question: str,
        llm: Callable[[str], str],
        *,
        model: str = "default",
        k: int = 8,
        token_budget: int = 1500,
        doc_ids: Sequence[str] | None = None,
        version: Any | None = None,
        instructions: str = DEFAULT_INSTRUCTIONS,
        count_tokens: Callable[[str], int] | None = None,
        cache_key: str = "content",
    ) -> Answer:
        """Retrieve, build a deduplicated context, and call ``llm(prompt)`` unless the answer is cached.

        ``cache_key="content"`` (default) keys the cache on the model, the
        instructions, the question and the exact passage texts, in order. Version
        labels in the prompt are treated as metadata, so when a new version keeps
        the same evidence, the cached answer is reused instead of paying for a
        new LLM call. ``cache_key="prompt"`` keys on the full prompt text instead.

        Either way, different evidence means a different key, so a cached answer
        is never served for changed context. Cached answers are also deleted when
        a paragraph they cited is removed or edited in a later version.
        """
        if cache_key not in ("content", "prompt"):
            raise ValueError("cache_key must be 'content' or 'prompt'")
        hits = self.search(question, k, doc_ids=doc_ids, version=version)
        kwargs = {"count_tokens": count_tokens} if count_tokens else {}
        context = build_context(hits, token_budget=token_budget, **kwargs)
        prompt = build_prompt(question, context, instructions)
        if cache_key == "content":
            key_text = json.dumps([instructions, question, [h.hash for h in context.passages]])
        else:
            key_text = prompt
        cache = self.cache
        cached = cache.get(model, key_text)
        if cached is not None:
            return Answer(cached, context, prompt, cached=True)
        response = llm(prompt)
        cache.put(model, key_text, response, sources=context.passages)
        return Answer(response, context, prompt, cached=False)


class Answer:
    def __init__(self, text: str, context: Context, prompt: str, cached: bool) -> None:
        self.text = text
        self.context = context
        self.prompt = prompt
        self.cached = cached

    def __repr__(self) -> str:
        return f"Answer(cached={self.cached}, passages={len(self.context.passages)}, text={self.text[:60]!r})"

