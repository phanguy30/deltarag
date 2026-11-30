import numpy as np
import pytest

from deltarag import VersionedCorpus

int8 = pytest.importorskip("deltarag._int8")


class RandomEmbedder:
    """Random unit vectors keyed by text, so tests can compare backends on the same vectors."""

    def __init__(self, dim=96):
        self.dim = dim

    def _vec(self, text):
        rng = np.random.default_rng(abs(hash(text)) % (2**32))
        v = rng.normal(size=self.dim).astype(np.float32)
        return (v / np.linalg.norm(v)).tolist()

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def test_index_scores_close_to_float():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 128)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    ix = int8.Int8Index(128)
    assert ix.add(x[:300]) == 0 and ix.add(x[300:]) == 300  # appends
    q = x[7]
    approx = ix.scores(q, np.array([], dtype=np.int64))
    assert np.max(np.abs(approx - x @ q)) < 0.02
    idx, _ = ix.search(q, np.array([], dtype=np.int64), 1)
    assert idx[0] == 7
    assert ix.memory_bytes < x.nbytes / 3.5


def test_index_rejects_bad_input():
    ix = int8.Int8Index(4)
    with pytest.raises(ValueError):
        ix.add(np.zeros((1, 5), dtype=np.float32))
    ix.add(np.ones((2, 4), dtype=np.float32))
    with pytest.raises(IndexError):
        ix.search(np.ones(4, dtype=np.float32), np.array([5], dtype=np.int64), 1)


def test_int8_backend_matches_numpy_results():
    emb = RandomEmbedder()
    paras = [f"paragraph number {i} about topic {i % 17}" for i in range(2000)]
    a = VersionedCorpus(embedder=emb, backend="numpy")
    b = VersionedCorpus(embedder=emb, backend="int8")
    for c in (a, b):
        c.ingest("doc", 1, paras[:1200])
        c.ingest("doc", 2, paras[400:])  # second version: incremental index append
    overlap = []
    for i in range(0, 2000, 40):
        q = f"query {i}"
        ha = [h.hash for h in a.search(q, 10)]
        hb = [h.hash for h in b.search(q, 10)]
        overlap.append(len(set(ha) & set(hb)) / 10)
        # Exact rescoring: the int8 results carry exact float scores.
        sa = {h.hash: h.score for h in a.search(q, 10)}
        for h in b.search(q, 10):
            if h.hash in sa:
                assert abs(h.score - sa[h.hash]) < 1e-5
    assert np.mean(overlap) >= 0.99
    assert b.stats()["index_bytes"] < a.stats()["index_bytes"] / 3


def test_auto_backend_picks_int8():
    assert VersionedCorpus(embedder=RandomEmbedder(), backend="auto").backend == "int8"
