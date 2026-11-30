"""LLM answer cache stored in the corpus database.

Entries are keyed by a hash of (model, prompt). Each entry can record the
paragraphs it was built from; when a later version of a document removes or
edits one of those paragraphs, the entry is deleted as part of that version's
commit. Entries for unaffected paragraphs survive updates.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

from .types import Hit

if TYPE_CHECKING:
    from .corpus import VersionedCorpus


def cache_key(model: str, prompt: str) -> str:
    return hashlib.sha256(json.dumps([model, prompt]).encode("utf-8")).hexdigest()


class AnswerCache:
    def __init__(self, corpus: VersionedCorpus) -> None:
        self._corpus = corpus

    def get(self, model: str, prompt: str) -> str | None:
        key = cache_key(model, prompt)
        c = self._corpus
        with c._lock:
            row = c._db.execute("SELECT response FROM cache WHERE key = ?", (key,)).fetchone()
            with c._tx() as db:
                if row is None:
                    c._bump(db, "cache_misses", 1)
                    return None
                db.execute("UPDATE cache SET hits = hits + 1 WHERE key = ?", (key,))
                c._bump(db, "cache_hits", 1)
            return row[0]

    def put(
        self,
        model: str,
        prompt: str,
        response: str,
        sources: Iterable[Hit] | Iterable[tuple[str, str]] = (),
    ) -> None:
        """Stores a response. ``sources`` are the hits used, or (doc_id, content_hash) pairs."""
        key = cache_key(model, prompt)
        pairs: set[tuple[str, str]] = set()
        for s in sources:
            if isinstance(s, Hit):
                pairs.update((src.doc_id, s.hash) for src in s.sources)
            else:
                pairs.add((s[0], s[1]))
        c = self._corpus
        with c._lock, c._tx() as db:
            db.execute(
                "INSERT OR REPLACE INTO cache(key, model, response, created_at, hits) VALUES (?, ?, ?, ?, 0)",
                (key, model, response, time.time()),
            )
            db.execute("DELETE FROM cache_sources WHERE key = ?", (key,))
            db.executemany(
                "INSERT INTO cache_sources(key, doc_id, hash) VALUES (?, ?, ?)",
                [(key, d, h) for d, h in sorted(pairs)],
            )

    def cached(
        self,
        model: str,
        prompt: str,
        call: Callable[[str], str],
        sources: Iterable[Hit] | Iterable[tuple[str, str]] = (),
    ) -> str:
        hit = self.get(model, prompt)
        if hit is not None:
            return hit
        response = call(prompt)
        self.put(model, prompt, response, sources)
        return response

    def clear(self) -> None:
        c = self._corpus
        with c._lock, c._tx() as db:
            db.execute("DELETE FROM cache")
            db.execute("DELETE FROM cache_sources")

    def __len__(self) -> int:
        c = self._corpus
        with c._lock:
            return c._db.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
