"""LangChain integration: a retriever and an LLM cache backed by a VersionedCorpus.

Requires ``langchain-core`` (``pip install deltarag[langchain]``). Embedding
models need no adapter: any LangChain ``Embeddings`` can be passed straight to
``VersionedCorpus(embedder=...)``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, Literal

try:
    from langchain_core.caches import RETURN_VAL_TYPE, BaseCache
    from langchain_core.callbacks import CallbackManagerForRetrieverRun
    from langchain_core.documents import Document
    from langchain_core.messages import message_to_dict, messages_from_dict
    from langchain_core.outputs import ChatGeneration, Generation
    from langchain_core.retrievers import BaseRetriever
    from pydantic import ConfigDict
except ImportError as exc:  # pragma: no cover
    raise ImportError("deltarag.langchain needs langchain-core: pip install 'deltarag[langchain]'") from exc

from .cache import AnswerCache
from .corpus import VersionedCorpus
from .types import Change, Hit, Source


def _source_dict(s: Source) -> dict[str, Any]:
    return {"doc_id": s.doc_id, "version": s.version, "position": s.position, "status": s.status}


def _hit_document(hit: Hit) -> Document:
    first = hit.sources[0]
    return Document(
        page_content=hit.text,
        id=hit.hash,
        metadata={
            "content_hash": hit.hash,
            "score": hit.score,
            "doc_id": first.doc_id,
            "version": first.version,
            "position": first.position,
            "status": first.status,
            "sources": [_source_dict(s) for s in hit.sources],
        },
    )


def _change_document(doc_id: str, since: Any, change: Change) -> Document:
    return Document(
        page_content=change.text or "",
        id=change.hash,
        metadata={
            "content_hash": change.hash,
            "score": change.score,
            "doc_id": doc_id,
            "position": change.position,
            "status": change.status,
            "since": since,
            "first_seen": change.first_seen,
            "old_text": change.old_text,
            "similarity": change.similarity,
        },
    )


class DeltaRagRetriever(BaseRetriever):
    """Retrieves from a VersionedCorpus.

    Modes:
        "latest": the latest version of each document (default).
        "version": only ``version`` in each document.
        "all_versions": every committed version.
        "new_since": only text added or edited after ``since``, in each of ``doc_ids``.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    corpus: VersionedCorpus
    k: int = 5
    mode: Literal["latest", "version", "all_versions", "new_since"] = "latest"
    doc_ids: list[str] | None = None
    version: Any = None
    since: Any = None
    include_modified: bool = True
    min_score: float | None = None

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        if self.mode == "new_since":
            if self.since is None:
                raise ValueError("mode='new_since' needs since=...")
            doc_ids = self.doc_ids if self.doc_ids is not None else self.corpus.documents()
            docs: list[Document] = []
            for d in doc_ids:
                if self.since not in self.corpus.versions(d):
                    continue
                for c in self.corpus.new_since(
                    d, self.since, query, k=self.k, include_modified=self.include_modified
                ):
                    docs.append(_change_document(d, self.since, c))
            docs.sort(key=lambda doc: -(doc.metadata["score"] or 0.0))
            return docs[: self.k]
        if self.mode == "version" and self.version is None:
            raise ValueError("mode='version' needs version=...")
        hits = self.corpus.search(
            query,
            self.k,
            doc_ids=self.doc_ids,
            version=self.version if self.mode == "version" else None,
            all_versions=self.mode == "all_versions",
            min_score=self.min_score,
        )
        return [_hit_document(h) for h in hits]


class DeltaRagLLMCache(BaseCache):
    """A LangChain LLM cache stored in the corpus database.

    Use with ``langchain_core.globals.set_llm_cache(DeltaRagLLMCache(corpus))``.
    The key is the full prompt plus the model settings, so a prompt built from
    changed context is a cache miss rather than a stale hit. For automatic
    invalidation when cited paragraphs change, use ``VersionedCorpus.answer``
    or ``AnswerCache.put(..., sources=hits)``.
    """

    def __init__(self, corpus: VersionedCorpus) -> None:
        self._cache = AnswerCache(corpus)

    def lookup(self, prompt: str, llm_string: str) -> RETURN_VAL_TYPE | None:
        raw = self._cache.get(llm_string, prompt)
        if raw is None:
            return None
        out: list[Generation] = []
        for g in json.loads(raw):
            if g["type"] == "chat":
                message = messages_from_dict([g["message"]])[0]
                out.append(ChatGeneration(message=message, generation_info=g.get("info")))
            else:
                out.append(Generation(text=g["text"], generation_info=g.get("info")))
        return out

    def update(self, prompt: str, llm_string: str, return_val: RETURN_VAL_TYPE) -> None:
        # Plain JSON rather than langchain_core.load, so reading the cache never instantiates classes.
        items = []
        for g in return_val:
            if isinstance(g, ChatGeneration):
                items.append({"type": "chat", "message": message_to_dict(g.message), "info": g.generation_info})
            else:
                items.append({"type": "text", "text": g.text, "info": g.generation_info})
        self._cache.put(llm_string, prompt, json.dumps(items))

    def clear(self, **kwargs: Any) -> None:
        self._cache.clear()


__all__: Sequence[str] = ["DeltaRagLLMCache", "DeltaRagRetriever"]
