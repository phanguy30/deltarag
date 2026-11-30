"""Building LLM context from search hits: deduplicate, pack to a token budget, keep citations."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from . import text as T
from .types import Hit, Source

DEFAULT_INSTRUCTIONS = (
    "Answer the question using only the numbered context passages. "
    "Cite passages by their number in square brackets, for example [2]. "
    "If the context does not contain the answer, say so."
)


def default_token_count(text: str) -> int:
    """Rough estimate (about 4 characters per token). Pass a real tokenizer for exact budgets."""
    return max(1, (len(text) + 3) // 4)


def format_sources(sources: Sequence[Source]) -> str:
    by_doc: dict[str, list[str]] = {}
    for s in sources:
        versions = by_doc.setdefault(s.doc_id, [])
        v = str(s.version)
        if v not in versions:
            versions.append(v)
    return "; ".join(f"{doc} {', '.join(vs)}" for doc, vs in by_doc.items())


@dataclass
class Context:
    text: str
    passages: list[Hit] = field(default_factory=list)
    citations: dict[int, list[Source]] = field(default_factory=dict)
    tokens: int = 0
    dropped_duplicates: int = 0
    dropped_over_budget: int = 0


def build_context(
    hits: Sequence[Hit],
    *,
    token_budget: int = 1500,
    count_tokens: Callable[[str], int] = default_token_count,
    near_duplicate_threshold: float = 0.9,
) -> Context:
    """Packs hits (best first) into a numbered context block.

    Exact duplicates are already merged by search (one hit per distinct text,
    listing every document and version it appears in). Near duplicates, such as
    boilerplate with one word changed, are dropped here. Passages that don't fit
    the budget are skipped, and a smaller passage further down may still fit.
    """
    ctx = Context(text="")
    kept_sets: list[frozenset[str]] = []
    blocks: list[str] = []
    for hit in hits:
        toks = T.token_set(hit.text)
        if any(T.jaccard(toks, s) >= near_duplicate_threshold for s in kept_sets):
            ctx.dropped_duplicates += 1
            continue
        n = len(ctx.passages) + 1
        block = f"[{n}] ({format_sources(hit.sources)}) {hit.text}"
        cost = count_tokens(block)
        if ctx.tokens + cost > token_budget:
            ctx.dropped_over_budget += 1
            continue
        kept_sets.append(toks)
        blocks.append(block)
        ctx.passages.append(hit)
        ctx.citations[n] = list(hit.sources)
        ctx.tokens += cost
    ctx.text = "\n\n".join(blocks)
    return ctx


def build_prompt(question: str, context: Context, instructions: str = DEFAULT_INSTRUCTIONS) -> str:
    """Static instructions first, then context, then the question.

    Keeping the unchanging part at the start lets provider prompt caching reuse it.
    """
    return f"{instructions}\n\nContext:\n{context.text}\n\nQuestion: {question}\nAnswer:"
