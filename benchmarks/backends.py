"""Compares the NumPy and C++ int8 search backends on the same corpus.

Vectors are synthetic (clustered, 384 dimensions, like a small sentence
embedding model), so the comparison covers memory, latency and how often int8
search returns the same top 10 as exact float search. It doesn't measure
embedding quality.

    python benchmarks/backends.py --sizes 50000 200000
"""

from __future__ import annotations

import argparse
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from deltarag import VersionedCorpus


class TableEmbedder:
    """Looks up precomputed vectors: text "p<i>" maps to row i, "q<i>" to query i."""

    def __init__(self, docs: np.ndarray, queries: np.ndarray) -> None:
        self.docs = docs
        self.queries = queries

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        return [self.docs[int(t[1:])] for t in texts]

    def embed_query(self, text: str) -> np.ndarray:
        return self.queries[int(text[1:])]


def clustered(rng: np.random.Generator, n: int, dim: int, clusters: int = 200) -> np.ndarray:
    centers = rng.normal(size=(clusters, dim)).astype(np.float32)
    x = centers[rng.integers(0, clusters, size=n)] + 0.6 * rng.normal(size=(n, dim)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def run(n: int, dim: int, n_queries: int, k: int) -> list[str]:
    rng = np.random.default_rng(n)
    docs = clustered(rng, n, dim)
    queries = docs[rng.integers(0, n, size=n_queries)] + 0.3 * rng.normal(size=(n_queries, dim)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    emb = TableEmbedder(docs, queries)

    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "bench.sqlite")
        t0 = time.perf_counter()
        with VersionedCorpus(path, embedder=emb, batch_size=4096) as c:
            c.ingest("doc", 1, [f"p{i}" for i in range(n)])
        ingest_s = time.perf_counter() - t0

        results = {}
        rows = []
        for backend in ("numpy", "int8"):
            with VersionedCorpus(path, embedder=emb, backend=backend) as c:
                t0 = time.perf_counter()
                c.search("q0", k)  # builds the in-memory index
                build_s = time.perf_counter() - t0
                lat, tops = [], []
                for i in range(n_queries):
                    t0 = time.perf_counter()
                    hits = c.search(f"q{i}", k)
                    lat.append((time.perf_counter() - t0) * 1000)
                    tops.append([h.hash for h in hits])
                results[backend] = tops
                mem = c.stats()["index_bytes"]
            rows.append((backend, mem, build_s, lat))

    exact = results["numpy"]
    overlap = statistics.mean(len(set(a) & set(b)) / k for a, b in zip(exact, results["int8"]))
    out = []
    for backend, mem, build_s, lat in rows:
        lat.sort()
        recall = "1.000 (exact)" if backend == "numpy" else f"{overlap:.3f}"
        out.append(
            f"| {n:,} | {backend} | {mem / 2**20:.1f} MiB | {build_s:.2f} s | "
            f"{statistics.median(lat):.2f} / {lat[int(len(lat) * 0.95) - 1]:.2f} ms | {recall} |"
        )
    print(f"n={n:,}: ingest {ingest_s:.1f} s", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[50_000, 200_000])
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", default="benchmarks/backends.md")
    args = ap.parse_args()

    lines = [
        "| Passages | Backend | Index memory | First-search build | Search p50 / p95 | Recall@10 vs exact |",
        "|---|---|---|---|---|---|",
    ]
    for n in args.sizes:
        lines += run(n, args.dim, args.queries, args.k)
    note = (
        f"Synthetic clustered vectors, {args.dim} dimensions, {args.queries} queries, k={args.k}. "
        "The NumPy figure includes the float32 matrix plus the cached copy for the search scope. "
        "int8 search rescored the top 4k candidates exactly."
    )
    report = "\n".join(lines) + "\n\n" + note + "\n"
    print(report)
    Path(args.out).write_text("# Search backends: NumPy vs C++ int8\n\n" + report)


if __name__ == "__main__":
    main()
