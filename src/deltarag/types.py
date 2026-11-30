"""Result types returned by VersionedCorpus."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Source:
    """One place a passage appears: a paragraph position in a document version."""

    doc_id: str
    version: Any
    position: int
    status: str | None = None  # status vs the previous version: "new" | "modified" | "unchanged"


@dataclass
class Hit:
    """A search result. Identical text appearing in several places is returned once, with every source."""

    hash: str
    text: str
    score: float
    sources: list[Source]


@dataclass
class Change:
    status: str  # "new" | "modified" | "removed" | "unchanged"
    hash: str | None
    text: str | None
    position: int | None
    old_text: str | None = None
    old_position: int | None = None
    similarity: float | None = None
    first_seen: Any = None
    score: float | None = None


@dataclass
class DiffResult:
    doc_id: str
    old_version: Any
    new_version: Any
    changes: list[Change]

    def _with(self, status: str) -> list[Change]:
        return [c for c in self.changes if c.status == status]

    @property
    def added(self) -> list[Change]:
        return self._with("new")

    @property
    def modified(self) -> list[Change]:
        return self._with("modified")

    @property
    def removed(self) -> list[Change]:
        return self._with("removed")

    @property
    def unchanged(self) -> list[Change]:
        return self._with("unchanged")

    def summary(self) -> dict[str, int]:
        out = {"new": 0, "modified": 0, "removed": 0, "unchanged": 0}
        for c in self.changes:
            out[c.status] += 1
        return out


@dataclass
class IngestResult:
    doc_id: str
    version: Any
    paragraphs: int
    embedded: int  # texts sent to the embedder for this version (across crash and resume)
    extracted: int  # texts sent to the fact extractor for this version
    changes: dict[str, int] = field(default_factory=dict)
    skipped: bool = False  # True when the same version with the same content was already committed

    @property
    def reused(self) -> int:
        return self.paragraphs - self.embedded


@dataclass(frozen=True)
class LineageStep:
    version: Any
    position: int | None
    status: str  # "new" | "modified" | "unchanged" | "removed"
    text: str | None


@dataclass
class PassageHistory:
    doc_id: str
    hash: str
    steps: list[LineageStep]
    in_latest: bool

    @property
    def first_seen(self) -> Any:
        return self.steps[0].version if self.steps else None

    @property
    def last_seen(self) -> Any:
        present = [s for s in self.steps if s.status != "removed"]
        return present[-1].version if present else None

    def first_containing(self, quote: str) -> Any:
        """The earliest version in this paragraph's lineage whose text contains ``quote``."""
        from .text import normalize

        q = normalize(quote)
        for s in self.steps:
            if s.text is not None and q in s.text:
                return s.version
        return None


@dataclass
class Fact:
    subject: str
    relation: str
    object: str
    sources: list[Source]


@dataclass
class FactTimeline:
    doc_id: str
    subject: str
    relation: str
    object: str
    first_seen: Any
    last_seen: Any
    in_latest: bool
