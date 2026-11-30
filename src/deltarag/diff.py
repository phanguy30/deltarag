"""Paragraph-level matching between two versions of a document.

Identical paragraphs are matched by content hash. The rest are matched as
"modified" when their word-set Jaccard similarity is at least the threshold,
best pairs first. Anything left over is "new" (only in the newer version) or
"removed" (only in the older one).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from . import text as T


@dataclass(frozen=True)
class Para:
    position: int
    hash: str
    text: str


@dataclass(frozen=True)
class Match:
    status: str  # "unchanged" | "modified" | "new" | "removed"
    new_position: int | None
    old_position: int | None
    similarity: float | None


def match_paragraphs(old: list[Para], new: list[Para], threshold: float = 0.8) -> list[Match]:
    """Returns one Match per paragraph of `new`, plus one "removed" Match per unmatched paragraph of `old`.

    The result is ordered by new position, with removed paragraphs last in old order. Deterministic.
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")

    # 1. Exact matches by hash. Duplicates pair up in document order.
    old_by_hash: dict[str, list[int]] = defaultdict(list)
    for p in old:
        old_by_hash[p.hash].append(p.position)
    for positions in old_by_hash.values():
        positions.reverse()  # pop() then yields the earliest position first

    result: dict[int, Match] = {}
    matched_old: set[int] = set()
    unmatched_new: list[Para] = []
    for p in new:
        bucket = old_by_hash.get(p.hash)
        if bucket:
            old_pos = bucket.pop()
            matched_old.add(old_pos)
            result[p.position] = Match("unchanged", p.position, old_pos, 1.0)
        else:
            unmatched_new.append(p)

    unmatched_old = [p for p in old if p.position not in matched_old]

    # 2. Near matches among the leftovers, using an inverted index over word sets.
    old_sets = {p.position: T.token_set(p.text) for p in unmatched_old}
    index: dict[str, list[int]] = defaultdict(list)
    for pos, toks in old_sets.items():
        for tok in toks:
            index[tok].append(pos)

    pairs: list[tuple[float, int, int]] = []
    for p in unmatched_new:
        ns = T.token_set(p.text)
        if not ns:
            continue
        candidates: set[int] = set()
        for tok in ns:
            candidates.update(index.get(tok, ()))
        for old_pos in candidates:
            os_ = old_sets[old_pos]
            # Size filter: Jaccard can't exceed min/max of the set sizes.
            small, large = sorted((len(ns), len(os_)))
            if large == 0 or small / large < threshold:
                continue
            sim = T.jaccard(ns, os_)
            if sim >= threshold:
                pairs.append((sim, p.position, old_pos))

    pairs.sort(key=lambda t: (-t[0], t[1], t[2]))
    used_new: set[int] = set()
    for sim, new_pos, old_pos in pairs:
        if new_pos in used_new or old_pos in matched_old:
            continue
        used_new.add(new_pos)
        matched_old.add(old_pos)
        result[new_pos] = Match("modified", new_pos, old_pos, round(sim, 6))

    for p in unmatched_new:
        if p.position not in result:
            result[p.position] = Match("new", p.position, None, None)

    ordered = [result[p.position] for p in new]
    ordered.extend(
        Match("removed", None, p.position, None) for p in old if p.position not in matched_old
    )
    return ordered
