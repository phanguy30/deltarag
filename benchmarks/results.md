# Synthetic benchmark results

| Metric | Value |
|---|---|
| Documents x versions | 30 x 6 |
| Paragraphs ingested | 47,051 |
| Texts embedded by deltarag | 10,947 |
| Embedding calls saved | 76.7% |
| Diff: modified precision / recall | 100.0% / 100.0% |
| Diff: new precision / recall | 100.0% / 100.0% |
| Same questions re-asked after an update | 1,500 |
|   answered from cache (LLM call saved) | 50.5% |
|   cached answers built on outdated text | 0 |
| Duplicate slots in a plain store's top-10 (all versions) | 71.5% |
| Ingest time (all versions) | 3.9 s |
| Search latency over 8,175 latest passages, p50 / p95 | 0.4 / 0.5 ms |

Settings: 250 paragraphs per report (20 shared boilerplate), yearly edit 6%, remove 3%, add 5%, 10 questions per company per year, seed 7, HashEmbedder(384).
