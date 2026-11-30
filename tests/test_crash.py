"""Crash safety: kill the process at every ingest stage, then reopen and compare with a clean run."""

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from deltarag import HashEmbedder, VersionedCorpus

from .conftest import V2022, V2023, V2024

SRC = str(Path(__file__).resolve().parents[1] / "src")

CHILD = textwrap.dedent(
    """
    import os, sys
    sys.path.insert(0, {src!r})
    from deltarag import HashEmbedder, VersionedCorpus
    from tests_data import VERSIONS

    path, stage, nth = sys.argv[1], sys.argv[2], int(sys.argv[3])
    seen = 0

    def hook(s):
        global seen
        if s == stage:
            seen += 1
            if seen == nth:
                os._exit(17)  # no cleanup, like a power cut or kill -9

    c = VersionedCorpus(path, embedder=HashEmbedder(), batch_size=2, recover="none")
    c._fault_hook = hook
    for v, paras in VERSIONS:
        c.ingest("acme", v, paras)
    os._exit(0)
    """
)

VERSIONS = [(2022, V2022), (2023, V2023), (2024, V2024)]


def snapshot(c: VersionedCorpus):
    db = c._db
    return {
        "versions": db.execute(
            "SELECT doc_id, version, seq, status, embedded FROM versions ORDER BY doc_id, seq"
        ).fetchall(),
        "paragraphs": db.execute("SELECT * FROM paragraphs ORDER BY doc_id, version, pos").fetchall(),
        "contents": db.execute(
            "SELECT hash, text, embedding IS NOT NULL FROM contents ORDER BY hash"
        ).fetchall(),
        "changes": db.execute(
            "SELECT * FROM changes ORDER BY doc_id, version, status, new_pos, old_pos"
        ).fetchall(),
        "search": [(h.hash, round(h.score, 6)) for h in c.search("semiconductor suppliers", 3)],
        "texts_embedded": c.stats()["texts_embedded"],
    }


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("ref") / "ref.sqlite")
    c = VersionedCorpus(path, embedder=HashEmbedder(), batch_size=2)
    for v, paras in VERSIONS:
        c.ingest("acme", v, paras)
    snap = snapshot(c)
    c.close()
    return snap


@pytest.fixture(scope="module")
def child_script(tmp_path_factory):
    d = tmp_path_factory.mktemp("child")
    (d / "tests_data.py").write_text(f"VERSIONS = {VERSIONS!r}\n")
    script = d / "child.py"
    script.write_text(CHILD.format(src=SRC))
    return script


CRASH_POINTS = [
    ("after_pending", 1),
    ("after_embed_batch", 1),
    ("after_embed_batch", 3),
    ("before_commit", 1),
    ("after_pending", 2),
    ("after_embed_batch", 4),
    ("before_commit", 2),
    ("before_commit", 3),
]


@pytest.mark.parametrize("stage,nth", CRASH_POINTS)
def test_crash_then_recover_matches_clean_run(tmp_path, child_script, reference, stage, nth):
    path = str(tmp_path / "crash.sqlite")
    proc = subprocess.run([sys.executable, str(child_script), path, stage, str(nth)], cwd=child_script.parent)
    assert proc.returncode == 17, "the child should have crashed at the chosen point"

    # Before recovery, readers only see committed versions.
    with VersionedCorpus(path, embedder=HashEmbedder(), recover="none") as c:
        committed = c.versions("acme") if c.documents() else []
        assert len(c.pending()) == 1
        for h in c.search("anything", 10):
            assert all(s.version in committed for s in h.sources)

    # Reopen with the default (roll forward), then finish the remaining versions.
    with VersionedCorpus(path, embedder=HashEmbedder(), batch_size=2) as c:
        assert c.pending() == []
        for v, paras in VERSIONS:
            c.ingest("acme", v, paras)  # already committed ones are no-ops
        snap = snapshot(c)

    assert snap == reference
    # Work committed before the crash was not repeated: total embeddings equal the clean run.
    assert snap["texts_embedded"] == reference["texts_embedded"]


def test_crash_inside_embedder_call(tmp_path):
    """The embedder itself fails mid-batch (for example an API error). Nothing partial is visible."""

    class Flaky(HashEmbedder):
        def __init__(self, fail_on_call):
            super().__init__()
            self.fail_on_call = fail_on_call

        def embed_documents(self, texts):
            if self.calls + 1 == self.fail_on_call:
                self.calls += 1
                raise ConnectionError("embedding API unavailable")
            return super().embed_documents(texts)

    path = str(tmp_path / "flaky.sqlite")
    c = VersionedCorpus(path, embedder=Flaky(fail_on_call=5), batch_size=2)  # 2022 uses calls 1-3; 2023 fails on its 2nd batch
    c.ingest("acme", 2022, V2022)
    with pytest.raises(ConnectionError):
        c.ingest("acme", 2023, V2023)
    assert c.versions("acme") == [2022]
    assert c.pending() == [("acme", 2023)]
    c.close()

    emb = HashEmbedder()
    with VersionedCorpus(path, embedder=emb, batch_size=2) as c:
        assert c.versions("acme") == [2022, 2023]
        assert emb.texts_embedded == 1  # the one text whose batch failed; the first batch was kept


def test_rollback_pending(tmp_path):
    path = str(tmp_path / "rb.sqlite")
    c = VersionedCorpus(path, embedder=HashEmbedder())
    c.ingest("acme", 2022, V2022)

    def boom(stage):
        if stage == "before_commit":
            raise RuntimeError("simulated crash")

    c._fault_hook = boom
    with pytest.raises(RuntimeError):
        c.ingest("acme", 2023, V2023)
    c.close()

    with VersionedCorpus(path, embedder=HashEmbedder(), recover="back") as c:
        assert c.pending() == [] and c.versions("acme") == [2022]
        r = c.ingest("acme", 2023, V2023)
        assert r.embedded == 0  # embeddings from the rolled-back attempt are reused
