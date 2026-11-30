import threading

from deltarag import HashEmbedder, VersionedCorpus

from .conftest import V2022, V2023


class BlockingEmbedder(HashEmbedder):
    """Blocks inside embed_documents until released, like a slow embedding API."""

    def __init__(self):
        super().__init__()
        self.block = False
        self.entered = threading.Event()
        self.release = threading.Event()

    def embed_documents(self, texts):
        if self.block:
            self.entered.set()
            assert self.release.wait(10), "test timed out"
        return super().embed_documents(texts)


def test_search_while_ingest_waits_on_embedder(tmp_path):
    emb = BlockingEmbedder()
    c = VersionedCorpus(str(tmp_path / "c.sqlite"), embedder=emb)
    c.ingest("acme", 2022, V2022)

    emb.block = True
    t = threading.Thread(target=c.ingest, args=("acme", 2023, V2023))
    t.start()
    assert emb.entered.wait(10)

    # The ingest is stuck in an embedding call. Searches still run, and see only 2022.
    hits = c.search("semiconductor suppliers", 3)
    assert hits and all(s.version == 2022 for h in hits for s in h.sources)
    assert c.versions("acme") == [2022]
    assert c.pending() == [("acme", 2023)]

    emb.release.set()
    t.join(10)
    assert not t.is_alive()
    assert c.versions("acme") == [2022, 2023]
    c.close()


def test_parallel_ingest_of_many_documents(tmp_path):
    c = VersionedCorpus(str(tmp_path / "c.sqlite"), embedder=HashEmbedder(), batch_size=2)
    errors = []

    def work(i):
        try:
            for v, paras in ((2022, V2022), (2023, V2023)):
                c.ingest(f"doc{i}", v, paras + [f"Paragraph unique to document {i} in {v}."])
        except Exception as e:  # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not errors
    assert c.documents() == [f"doc{i}" for i in range(8)]
    assert all(c.versions(f"doc{i}") == [2022, 2023] for i in range(8))
    assert c.pending() == []
    # Shared paragraphs are stored once, whichever thread got there first.
    s = c.stats()
    assert s["distinct_texts"] == 8 + 16  # 8 shared texts across the two versions, 16 unique ones
    c.close()
