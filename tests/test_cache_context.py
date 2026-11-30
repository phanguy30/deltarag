from deltarag import Hit, Source, build_context, build_prompt

from .conftest import V2022, V2023


def test_answer_uses_cache(corpus):
    corpus.ingest("acme", 2022, V2022)
    calls = []

    def llm(prompt):
        calls.append(prompt)
        return "answer"

    a1 = corpus.answer("Who are the suppliers?", llm, model="m")
    a2 = corpus.answer("Who are the suppliers?", llm, model="m")
    assert not a1.cached and a2.cached and len(calls) == 1
    a3 = corpus.answer("Who are the suppliers?", llm, model="other-model")
    assert not a3.cached and len(calls) == 2
    s = corpus.stats()
    assert (s["cache_hits"], s["cache_misses"]) == (1, 2)


def test_only_answers_citing_changed_text_are_invalidated(corpus):
    corpus.ingest("acme", 2022, V2022)
    cache = corpus.cache
    supplier = corpus.search("suppliers semiconductor Asia", 1)[0]
    intro = corpus.search("designs and sells industrial sensors", 1)[0]
    cache.put("m", "q-supplier", "a1", sources=[supplier])
    cache.put("m", "q-intro", "a2", sources=[intro])

    # 2023 edits the supplier paragraph but keeps the company description.
    corpus.ingest("acme", 2023, V2023)
    assert cache.get("m", "q-supplier") is None
    assert cache.get("m", "q-intro") == "a2"
    assert corpus.stats()["cache_invalidated"] == 1


def test_invalidation_is_per_document(corpus):
    shared = "Shared boilerplate paragraph about risks and forward-looking statements in reports."
    corpus.ingest("acme", 1, [shared, "acme specific"])
    corpus.ingest("bolt", 1, [shared, "bolt specific"])
    corpus.cache.put("m", "q-bolt", "a", sources=[("bolt", corpus.search(shared, 1)[0].hash)])
    corpus.ingest("acme", 2, ["acme specific"])  # acme drops the shared text, bolt still has it
    assert corpus.cache.get("m", "q-bolt") == "a"


def _hit(text, doc="d", version=1, score=1.0):
    return Hit(hash=text, text=text, score=score, sources=[Source(doc, version, 0)])


def test_context_drops_near_duplicates_and_respects_budget():
    hits = [
        _hit("alpha beta gamma delta epsilon zeta eta theta iota kappa"),
        _hit("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda"),  # near duplicate
        _hit("x " * 400),  # too big for the budget
        _hit("short unrelated passage"),
    ]
    ctx = build_context(hits, token_budget=60)
    assert [h.text for h in ctx.passages] == [hits[0].text, hits[3].text]
    assert ctx.dropped_duplicates == 1 and ctx.dropped_over_budget == 1
    assert ctx.text.startswith("[1] (d 1) alpha") and "[2] (d 1) short" in ctx.text
    assert ctx.tokens <= 60


def test_context_lists_all_sources():
    hit = Hit("h", "boilerplate", 1.0, [Source("a", 2022, 0), Source("a", 2023, 0), Source("b", 2023, 3)])
    ctx = build_context([hit])
    assert ctx.text == "[1] (a 2022, 2023; b 2023) boilerplate"
    assert ctx.citations[1] == hit.sources


def test_prompt_puts_static_instructions_first():
    ctx = build_context([_hit("passage")])
    p1 = build_prompt("question one", ctx, instructions="RULES")
    p2 = build_prompt("question two", ctx, instructions="RULES")
    assert p1.startswith("RULES\n\nContext:") and p2.startswith("RULES\n\nContext:")


def test_cached_answer_survives_a_version_bump_when_evidence_is_unchanged(corpus):
    corpus.ingest("acme", 2022, V2022)
    calls = []

    def llm(prompt):
        calls.append(prompt)
        return "answer"

    corpus.answer("forward-looking statements risks uncertainties", llm, k=1)
    corpus.ingest("acme", 2023, V2023)  # the boilerplate is unchanged
    a = corpus.answer("forward-looking statements risks uncertainties", llm, k=1)
    assert a.cached and len(calls) == 1
    assert "2023" in a.prompt  # the prompt shows the new version label

    exact = corpus.answer("forward-looking statements risks uncertainties", llm, k=1, cache_key="prompt")
    assert not exact.cached
