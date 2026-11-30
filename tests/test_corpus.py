import pytest

from deltarag import HashEmbedder, UnknownVersionError, VersionedCorpus, VersionExistsError

from .conftest import BOILERPLATE, V2022, V2023, V2024


def test_ingest_embeds_only_new_text(corpus, embedder):
    r1 = corpus.ingest("acme", 2022, V2022)
    assert (r1.paragraphs, r1.embedded) == (5, 5)
    r2 = corpus.ingest("acme", 2023, V2023)
    # Boilerplate and the company description are unchanged, so only 3 texts are new.
    assert (r2.paragraphs, r2.embedded, r2.reused) == (5, 3, 2)
    assert r2.changes == {"new": 1, "modified": 2, "removed": 1, "unchanged": 2}
    assert embedder.texts_embedded == 8


def test_text_shared_across_documents_is_embedded_once(corpus, embedder):
    corpus.ingest("acme", 2022, [BOILERPLATE, "Acme makes sensors."])
    r = corpus.ingest("bolt", 2022, [BOILERPLATE, "Bolt makes bolts."])
    assert r.embedded == 1
    hits = corpus.search("forward-looking statements risks", 1)
    assert {s.doc_id for s in hits[0].sources} == {"acme", "bolt"}


def test_reingest_same_content_is_noop(corpus):
    corpus.ingest("acme", 2022, V2022)
    r = corpus.ingest("acme", 2022, "\n\n".join(V2022))
    assert r.skipped and r.embedded == 0
    assert corpus.versions("acme") == [2022]


def test_versions_are_immutable(corpus):
    corpus.ingest("acme", 2022, V2022)
    with pytest.raises(VersionExistsError):
        corpus.ingest("acme", 2022, V2023)


def test_version_labels_round_trip(corpus):
    corpus.ingest("doc", "v1", ["a"])
    corpus.ingest("doc", "v2", ["b"])
    assert corpus.versions("doc") == ["v1", "v2"]
    assert corpus.latest_version("doc") == "v2"
    with pytest.raises(TypeError):
        corpus.ingest("doc", 1.5, ["c"])


def test_diff(acme):
    d = acme.diff("acme", 2022, 2023)
    assert d.summary() == {"new": 1, "modified": 2, "removed": 1, "unchanged": 2}
    (mod_supplier, mod_revenue) = d.modified
    assert "materially reduce" in mod_supplier.text
    assert "materially" not in mod_supplier.old_text
    assert mod_supplier.similarity >= 0.8
    assert "board of directors" in d.removed[0].old_text
    assert "artificial intelligence" in d.added[0].text


def test_diff_defaults_to_latest(acme):
    assert acme.diff("acme", 2023).new_version == 2024
    with pytest.raises(UnknownVersionError):
        acme.diff("acme", 2019)


def test_search_latest_only_by_default(acme):
    hits = acme.search("board of directors independent members", 3)
    assert all(s.version == 2024 for h in hits for s in h.sources)
    assert not any("board of directors" in h.text for h in hits)


def test_search_specific_and_all_versions(acme):
    hits = acme.search("board of directors independent members", 1, version=2022)
    assert "board of directors" in hits[0].text
    hits = acme.search("board of directors independent members", 1, all_versions=True)
    assert "board of directors" in hits[0].text


def test_search_merges_identical_text(acme):
    (hit,) = acme.search("forward-looking statements risks uncertainties", 1, all_versions=True)
    assert hit.text == BOILERPLATE
    assert [s.version for s in hit.sources] == [2022, 2023, 2024]
    assert [s.status for s in hit.sources] == ["new", "unchanged", "unchanged"]


def test_new_since(acme):
    changes = acme.new_since("acme", 2022)
    statuses = sorted(c.status for c in changes)
    assert statuses.count("new") == 3 and "unchanged" not in statuses
    ai = next(c for c in changes if "artificial intelligence" in c.text)
    assert ai.first_seen == 2023
    robots = next(c for c in changes if "Beta Robotics" in c.text)
    assert robots.first_seen == 2024


def test_new_since_ranked_by_query(acme):
    top = acme.new_since("acme", 2022, "acquisition of warehouse robots", k=1)
    assert "Beta Robotics" in top[0].text
    only_new = acme.new_since("acme", 2022, include_modified=False)
    assert all(c.status == "new" for c in only_new)


def test_history_tracks_edits_and_removal(acme):
    (h,) = acme.history(V2022[2])  # supplier paragraph, edited in 2023, unchanged in 2024
    assert [s.version for s in h.steps] == [2022, 2023, 2024]
    assert [s.status for s in h.steps] == ["new", "modified", "unchanged"]
    assert h.first_seen == 2022 and h.in_latest

    (h,) = acme.history(V2022[4])  # board paragraph, removed in 2023
    assert [s.status for s in h.steps] == ["new", "removed"]
    assert h.last_seen == 2022 and not h.in_latest


def test_history_fuzzy_lookup(acme):
    (h,) = acme.history("We completed the acquisition of Beta Robotics, a maker of warehouse robots")
    assert h.first_seen == 2024
    assert acme.history("nothing like this exists anywhere", min_score=0.9) == []


def test_persistence(tmp_path):
    path = str(tmp_path / "c.sqlite")
    with VersionedCorpus(path, embedder=HashEmbedder()) as c:
        c.ingest("acme", 2022, V2022)
        c.ingest("acme", 2023, V2023)
    emb = HashEmbedder()
    with VersionedCorpus(path, embedder=emb) as c:
        assert c.versions("acme") == [2022, 2023]
        r = c.ingest("acme", 2024, V2024)
        assert r.embedded == 3
        assert c.search("Beta Robotics acquisition", 1)[0].sources[0].version == 2024
        assert c.text("acme", 2022).split("\n\n") == V2022


def test_history_by_exact_quote(acme):
    # A sentence inside a paragraph that was edited in 2023 and unchanged in 2024.
    (h,) = acme.history("suppliers in Asia for semiconductor components")
    assert [s.status for s in h.steps] == ["new", "modified", "unchanged"]
    # A quote added by the 2023 edit: the paragraph dates from 2022, the quote from 2023.
    (h,) = acme.history("materially reduce our revenue")
    assert h.first_seen == 2022
    assert h.first_containing("materially reduce our revenue") == 2023
