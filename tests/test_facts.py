import re

from deltarag import HashEmbedder, VersionedCorpus

from .conftest import V2022, V2023, V2024


class CountingExtractor:
    """Toy extractor: 'X acquired/supplies Y' style rules, counting calls."""

    def __init__(self):
        self.calls = 0

    def __call__(self, text):
        self.calls += 1
        out = []
        if m := re.search(r"acquisition of ([A-Z]\w+ [A-Z]\w+)", text):
            out.append(("Acme Corp", "acquired", m.group(1)))
        if "suppliers in Asia" in text:
            out.append(("Acme Corp", "depends on", "Asian suppliers"))
        if "board of directors" in text:
            out.append(("Acme Corp", "has board size", "seven"))
        if "artificial intelligence" in text:
            out.append(("Acme Corp", "exposed to", "EU AI regulation"))
        return out


def test_extractor_runs_only_on_new_text():
    ex = CountingExtractor()
    c = VersionedCorpus(embedder=HashEmbedder(), extractor=ex)
    c.ingest("acme", 2022, V2022)
    assert ex.calls == 5
    r = c.ingest("acme", 2023, V2023)
    assert ex.calls == 8 and r.extracted == 3
    c.ingest("acme", 2024, V2024)
    assert ex.calls == 11  # 2024 adds 3 new texts


def test_facts_in_latest_and_timeline():
    c = VersionedCorpus(embedder=HashEmbedder(), extractor=CountingExtractor())
    for v, paras in ((2022, V2022), (2023, V2023), (2024, V2024)):
        c.ingest("acme", v, paras)

    latest = {(f.subject, f.relation, f.object) for f in c.facts()}
    assert ("acme corp", "acquired", "beta robotics") in latest
    assert ("acme corp", "has board size", "seven") not in latest  # removed in 2023

    old = {(f.subject, f.relation, f.object) for f in c.facts(version=2022)}
    assert ("acme corp", "has board size", "seven") in old

    timeline = {(t.relation, t.object): t for t in c.fact_timeline("acme", subject="Acme Corp")}
    board = timeline[("has board size", "seven")]
    assert (board.first_seen, board.last_seen, board.in_latest) == (2022, 2022, False)
    ai = timeline[("exposed to", "eu ai regulation")]
    assert (ai.first_seen, ai.last_seen, ai.in_latest) == (2023, 2024, True)
    supplier = timeline[("depends on", "asian suppliers")]
    assert (supplier.first_seen, supplier.in_latest) == (2022, True)  # survives the 2023 edit


def test_facts_filter_and_sources():
    c = VersionedCorpus(embedder=HashEmbedder(), extractor=CountingExtractor())
    c.ingest("acme", 2024, V2024)
    (f,) = c.facts(relation="ACQUIRED")
    assert f.object == "beta robotics"
    assert f.sources[0].doc_id == "acme" and f.sources[0].position == 4
