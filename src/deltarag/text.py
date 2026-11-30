"""Text helpers: normalization, paragraph splitting, hashing and token sets."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

_WHITESPACE = re.compile(r"\s+")
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_TOKEN = re.compile(r"[a-z0-9]+")


def normalize(text: str) -> str:
    """Collapses runs of whitespace and strips the ends."""
    return _WHITESPACE.sub(" ", text).strip()


def content_hash(text: str) -> str:
    """Hash of the normalized text. Two paragraphs share a hash only if their normalized text is identical."""
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def split_paragraphs(content: str | Sequence[str]) -> list[str]:
    """Splits a document on blank lines, or normalizes a list of paragraphs. Empty paragraphs are dropped."""
    parts = _PARAGRAPH_BREAK.split(content) if isinstance(content, str) else list(content)
    out = []
    for part in parts:
        p = normalize(part)
        if p:
            out.append(p)
    return out


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def token_set(text: str) -> frozenset[str]:
    return frozenset(tokens(text))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)
