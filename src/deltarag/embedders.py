"""Embedders.

deltarag accepts any object with `embed_documents(list[str]) -> list[list[float]]` and
`embed_query(str) -> list[float]`. That is LangChain's `Embeddings` interface, so
any LangChain embedding model (OpenAI, HuggingFace, Ollama, ...) works as is.
"""

from __future__ import annotations

import hashlib
import math

from . import text as T


class HashEmbedder:
    """A deterministic, dependency-free embedder for tests and demos.

    Uses the hashing trick over words and word bigrams. It captures word
    overlap, not meaning, so use a real embedding model in production.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.calls = 0
        self.texts_embedded = 0

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        toks = T.tokens(text)
        features = toks + [a + " " + b for a, b in zip(toks, toks[1:])]
        for f in features:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            vec[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        self.texts_embedded += len(texts)
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)
