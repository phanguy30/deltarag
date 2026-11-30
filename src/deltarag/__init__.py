"""deltarag: change-aware, versioned retrieval for RAG."""

from .cache import AnswerCache
from .context import Context, build_context, build_prompt
from .corpus import (
    Answer,
    DeltaRagError,
    UnknownVersionError,
    VersionedCorpus,
    VersionExistsError,
)
from .embedders import HashEmbedder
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

__version__ = "0.1.0"

__all__ = [
    "Answer",
    "AnswerCache",
    "Change",
    "Context",
    "DeltaRagError",
    "DiffResult",
    "Fact",
    "FactTimeline",
    "HashEmbedder",
    "Hit",
    "IngestResult",
    "LineageStep",
    "PassageHistory",
    "Source",
    "UnknownVersionError",
    "VersionExistsError",
    "VersionedCorpus",
    "build_context",
    "build_prompt",
]
