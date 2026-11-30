# Search backends: NumPy vs C++ int8

| Passages | Backend | Index memory | First-search build | Search p50 / p95 | Recall@10 vs exact |
|---|---|---|---|---|---|
| 50,000 | numpy | 146.5 MiB | 0.18 s | 1.48 / 1.68 ms | 1.000 (exact) |
| 50,000 | int8 | 18.5 MiB | 0.29 s | 1.02 / 1.17 ms | 1.000 |
| 200,000 | numpy | 585.9 MiB | 0.83 s | 5.42 / 6.01 ms | 1.000 (exact) |
| 200,000 | int8 | 74.0 MiB | 1.21 s | 3.45 / 3.91 ms | 1.000 |

Synthetic clustered vectors, 384 dimensions, 200 queries, k=10. The NumPy figure includes the float32 matrix plus the cached copy for the search scope. int8 search rescored the top 4k candidates exactly.
