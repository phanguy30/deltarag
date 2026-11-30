"""Synthetic benchmark: yearly reports that change a little each year.

Generates C companies x Y years of reports. Each year, every paragraph is kept,
lightly edited, or removed, and new paragraphs are added, at the rates given on
the command line. Every report also contains shared boilerplate. Because the
generator knows the true change of every paragraph, diff accuracy can be scored.

The savings measured here follow from the chosen change rates, so treat them as
a demonstration of the mechanism. For numbers on real documents, run
examples/edgar_10k.py.

    python benchmarks/synthetic.py --companies 30 --years 6 --paragraphs 250
"""

from __future__ import annotations

import argparse
import random
import statistics
import time
from pathlib import Path

from deltarag import HashEmbedder, VersionedCorpus
from deltarag import text as T


def make_vocab(rng: random.Random, n: int) -> list[str]:
    syll = ["ka", "lo", "mi", "ra", "te", "su", "no", "vi", "pe", "do", "ga", "ze", "ri", "fa", "bu", "chi"]
    words = set()
    while len(words) < n:
        words.add("".join(rng.choice(syll) for _ in range(rng.randint(2, 4))))
    return sorted(words)


class Generator:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.rng = random.Random(args.seed)
        self.vocab = make_vocab(self.rng, 4000)

    def paragraph(self) -> str:
        return " ".join(self.rng.choice(self.vocab) for _ in range(self.rng.randint(50, 90))) + "."

    def edit(self, p: str) -> str:
        words = p.rstrip(".").split()
        for _ in range(self.rng.randint(2, 4)):
            words[self.rng.randrange(len(words))] = self.rng.choice(self.vocab)
        return " ".join(words) + "."

    def company_years(self, boilerplate: list[str]):
        """Yields (paragraphs, truth) per year. truth maps new position -> status."""
        a = self.args
        body = [self.paragraph() for _ in range(a.paragraphs - len(boilerplate))]
        yield boilerplate + body, {i: "new" for i in range(a.paragraphs)}
        for _ in range(a.years - 1):
            new_body, truth_body = [], []
            for p in body:
                r = self.rng.random()
                if r < a.remove_rate:
                    continue
                if r < a.remove_rate + a.edit_rate:
                    new_body.append(self.edit(p))
                    truth_body.append("modified")
                else:
                    new_body.append(p)
                    truth_body.append("unchanged")
            for _ in range(round(len(body) * a.add_rate)):
                i = self.rng.randrange(len(new_body) + 1)
                new_body.insert(i, self.paragraph())
                truth_body.insert(i, "new")
            body = new_body
            truth = {i: "unchanged" for i in range(len(boilerplate))}
            truth.update({len(boilerplate) + i: s for i, s in enumerate(truth_body)})
            yield boilerplate + body, truth


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--companies", type=int, default=30)
    ap.add_argument("--years", type=int, default=6)
    ap.add_argument("--paragraphs", type=int, default=250)
    ap.add_argument("--boilerplate", type=int, default=20)
    ap.add_argument("--edit-rate", type=float, default=0.06)
    ap.add_argument("--remove-rate", type=float, default=0.03)
    ap.add_argument("--add-rate", type=float, default=0.05)
    ap.add_argument("--questions", type=int, default=10, help="questions per company per year")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--db", default=":memory:")
    ap.add_argument("--out", default="benchmarks/results.md")
    args = ap.parse_args()

    gen = Generator(args)
    boilerplate = [gen.paragraph() for _ in range(args.boilerplate)]
    histories = {f"co{c:03d}": list(gen.company_years(boilerplate)) for c in range(args.companies)}

    embedder = HashEmbedder(dim=384)
    corpus = VersionedCorpus(args.db, embedder=embedder)
    llm_calls = 0

    def llm(prompt: str) -> str:
        nonlocal llm_calls
        llm_calls += 1
        return f"answer {llm_calls}"

    naive_embeds = 0
    confusion: dict[tuple[str, str], int] = {}
    ingest_time = 0.0
    reask_total = reask_hits = 0
    stale_answers = 0
    questions: dict[str, list[str]] = {}

    for year_i in range(args.years):
        year = 2015 + year_i
        # Ask this year's questions against the previous state, then update, then re-ask.
        if year_i > 0:
            for doc_id, qs in questions.items():
                for q in qs:
                    corpus.answer(q, llm, model="m", k=5, doc_ids=[doc_id])
        t0 = time.perf_counter()
        for doc_id, years in histories.items():
            paras, truth = years[year_i]
            r = corpus.ingest(doc_id, year, paras)
            naive_embeds += r.paragraphs
            if year_i > 0:
                d = corpus.diff(doc_id, year - 1, year)
                for c in d.changes:
                    if c.position is not None:
                        key = (truth[c.position], c.status)
                        confusion[key] = confusion.get(key, 0) + 1
        ingest_time += time.perf_counter() - t0
        if year_i > 0:
            for doc_id, qs in questions.items():
                latest = set(corpus.text(doc_id).split("\n\n"))
                for q in qs:
                    before = llm_calls
                    a = corpus.answer(q, llm, model="m", k=5, doc_ids=[doc_id])
                    reask_total += 1
                    if llm_calls == before:
                        reask_hits += 1
                        if any(h.text not in latest for h in a.context.passages):
                            stale_answers += 1
        # Questions for next year: 8 consecutive words from random current paragraphs.
        questions = {}
        for doc_id, years in histories.items():
            paras = years[year_i][0]
            qs = []
            for _ in range(args.questions):
                words = gen.rng.choice(paras[args.boilerplate :]).split()
                start = gen.rng.randrange(max(1, len(words) - 8))
                qs.append(" ".join(words[start : start + 8]))
            questions[doc_id] = qs

    s = corpus.stats()

    # Duplicates in a plain vector store: one row per (document, version, paragraph).
    dup_slots = total_slots = 0
    for doc_id, qs in list(questions.items())[:10]:
        for q in qs:
            hits = corpus.search(q, 10, doc_ids=[doc_id], all_versions=True)
            naive_rows = [h.hash for h in hits for _ in h.sources][:10]
            total_slots += len(naive_rows)
            dup_slots += len(naive_rows) - len(set(naive_rows))

    # Search latency on the latest versions.
    lat = []
    qlist = [q for qs in questions.values() for q in qs][:200]
    for q in qlist:
        t0 = time.perf_counter()
        corpus.search(q, 10)
        lat.append((time.perf_counter() - t0) * 1000)

    def recall(status: str) -> float:
        tot = sum(v for (t, _), v in confusion.items() if t == status)
        return confusion.get((status, status), 0) / tot if tot else 1.0

    def precision(status: str) -> float:
        tot = sum(v for (_, p), v in confusion.items() if p == status)
        return confusion.get((status, status), 0) / tot if tot else 1.0

    latest_passages = sum(len(y[-1][0]) for y in histories.values())
    rows = [
        ("Documents x versions", f"{args.companies} x {args.years}"),
        ("Paragraphs ingested", f"{naive_embeds:,}"),
        ("Texts embedded by deltarag", f"{s['texts_embedded']:,}"),
        ("Embedding calls saved", pct(1 - s["texts_embedded"] / naive_embeds)),
        ("Diff: modified precision / recall", f"{pct(precision('modified'))} / {pct(recall('modified'))}"),
        ("Diff: new precision / recall", f"{pct(precision('new'))} / {pct(recall('new'))}"),
        ("Same questions re-asked after an update", f"{reask_total:,}"),
        ("  answered from cache (LLM call saved)", pct(reask_hits / reask_total) if reask_total else "n/a"),
        ("  cached answers built on outdated text", f"{stale_answers}"),
        ("Duplicate slots in a plain store's top-10 (all versions)", pct(dup_slots / total_slots)),
        ("Ingest time (all versions)", f"{ingest_time:.1f} s"),
        (f"Search latency over {latest_passages:,} latest passages, p50 / p95",
         f"{statistics.median(lat):.1f} / {sorted(lat)[int(len(lat) * 0.95) - 1]:.1f} ms"),
    ]
    settings = (
        f"Settings: {args.paragraphs} paragraphs per report ({args.boilerplate} shared boilerplate), "
        f"yearly edit {args.edit_rate:.0%}, remove {args.remove_rate:.0%}, add {args.add_rate:.0%}, "
        f"{args.questions} questions per company per year, seed {args.seed}, HashEmbedder(384)."
    )
    lines = ["| Metric | Value |", "|---|---|"] + [f"| {a} | {b} |" for a, b in rows]
    report = "\n".join(lines) + "\n\n" + settings + "\n"
    print(report)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("# Synthetic benchmark results\n\n" + report)


if __name__ == "__main__":
    main()
