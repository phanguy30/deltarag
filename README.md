# deltarag

**Change-aware retrieval for RAG.** When a document gets a new version, deltarag
works out what actually changed, paragraph by paragraph. It then only re-embeds,
re-extracts and re-answers that part, and keeps the full version history
searchable.

```python
from deltarag import VersionedCorpus
from langchain_openai import OpenAIEmbeddings  # or any LangChain Embeddings

corpus = VersionedCorpus("filings.sqlite", embedder=OpenAIEmbeddings())

corpus.ingest("AAPL-10K", 2023, text_2023)
corpus.ingest("AAPL-10K", 2024, text_2024)   # embeds only new and edited paragraphs

corpus.diff("AAPL-10K", 2023, 2024)            # new / modified / removed paragraphs
corpus.new_since("AAPL-10K", 2023, "AI regulation")     # text added after 2023, ranked
corpus.history("subject to export controls")   # first seen, every edit, still there?
```

## Why

Most RAG pipelines treat documents as a flat pile of chunks. When a document is
updated, it is either re-indexed from scratch (re-paying for every embedding) or
replaced (losing the old version). Neither can answer the questions people ask
about documents that change over time:

- What's **new** in this contract, policy or annual report since last year?
- What **changed** between v3 and v4, and how much?
- When did this sentence **first appear**, and is it **still there**?

Annual reports, contracts, policies, API docs and wikis are mostly the same from
one version to the next. deltarag uses that to save cost and to answer those
questions.

## Features

| | |
|---|---|
| **Paragraph-level diffs** | Identical paragraphs are matched by content hash. Edited ones are matched by word-set Jaccard similarity (default ≥ 0.8), best pairs first. Each paragraph is labelled `new`, `modified`, `unchanged` or `removed`. |
| **Version queries** | `diff`, `new_since` (with `first_seen` per passage), `history` / `lineage` (a paragraph's every edit across versions, found by exact text, quote or similarity), and search limited to the latest version, one version, or all versions. |
| **Embed once** | Each distinct paragraph text is embedded once, however many versions or documents repeat it. |
| **Deduplicated results and context** | Search returns repeated text once, listing every document and version it appears in. `build_context` also drops near-duplicates and packs passages into a token budget, with citations. |
| **Change-aware answer cache** | `corpus.answer()` keys cached answers on the question plus the exact evidence. An answer survives a version bump when its evidence is unchanged, and is deleted when a paragraph it cited is edited or removed. Static instructions come first in the prompt, so provider prompt caching also hits. |
| **Incremental knowledge graph** | An optional `extractor` (for example an LLM call that returns `(subject, relation, object)` triples) runs only on new text. Facts keep their provenance, and `fact_timeline` shows when each fact appeared and disappeared. |
| **Crash-safe ingest** | A version stays invisible until it is fully embedded, extracted and diffed. A crash at any point leaves the database at "before" or (after automatic recovery) "after", and paid embedding work is never repeated. |
| **Concurrent use** | Searches never wait on embedding or LLM calls. Different documents can be ingested in parallel threads. |
| **C++ int8 search backend** | An optional pybind11 extension holds vectors as int8 (7.9× less memory than the NumPy backend at 200k passages) and is appended to incrementally. Candidates are picked by int8 score in C++, then ranked exactly with the stored float vectors. |
| **MCP server** | `deltarag-mcp` exposes `search`, `new_since`, `diff`, `history`, `fact_timeline` and more as tools, so Claude and other agents can query versioned documents directly. |
| **LangChain integration** | Works with any LangChain `Embeddings`, plus a `DeltaRagRetriever` (`latest`, `version`, `all_versions` and `new_since` modes) and a `DeltaRagLLMCache`. |

## Install

```bash
pip install -e ".[langchain,mcp]"   # from a clone; requires Python 3.10+
```

The core needs only NumPy. Storage is a single SQLite file. With a C++17
compiler, installing also builds the optional int8 backend. Without one it is
skipped, and everything runs on NumPy.

## Quick start

```bash
python examples/quickstart.py
```

```text
2022: 3 paragraphs, embedded 3, reused 0, {'new': 3, 'modified': 0, 'removed': 0, 'unchanged': 0}
2023: 3 paragraphs, embedded 2, reused 1, {'new': 1, 'modified': 1, 'removed': 1, 'unchanged': 1}
2024: 4 paragraphs, embedded 1, reused 3, {'new': 1, 'modified': 0, 'removed': 0, 'unchanged': 3}

What changed from 2022 to 2023?
  modified (0.88 similar): We depend on a small number of suppliers in Asia ... and materially reduce our revenue.
  new:      New regulation of artificial intelligence in the European Union may require us to ...
  removed:  Our board of directors has seven members, five of whom are independent.

History of the supplier risk paragraph:
  2022: new
  2023: modified
  2024: unchanged
```

## Answering questions

```python
def llm(prompt: str) -> str:          # any LLM call
    return client.messages.create(...).content[0].text

answer = corpus.answer("What supply chain risks does Acme report?", llm, model="my-model")
answer.text           # the LLM's answer, citing passages as [1], [2], ...
answer.context        # passages used, with citations (document and versions)
answer.cached         # True if no LLM call was needed
```

## With LangChain

```python
from langchain_core.globals import set_llm_cache
from langchain_core.runnables import RunnablePassthrough
from deltarag.langchain import DeltaRagLLMCache, DeltaRagRetriever

retriever = DeltaRagRetriever(corpus=corpus, k=5)                        # latest versions
changes = DeltaRagRetriever(corpus=corpus, mode="new_since", since=2022)  # only text added after 2022

chain = {"context": retriever, "question": RunnablePassthrough()} | prompt | llm
set_llm_cache(DeltaRagLLMCache(corpus))
```

Each returned `Document` carries `doc_id`, `version`, `status`, `content_hash`
and, for repeated text, every place it appears (`sources`).

## Search backends

```python
corpus = VersionedCorpus("big.sqlite", embedder=emb, backend="int8")   # or "auto"
```

| Backend | Memory | How it scores |
|---|---|---|
| `numpy` (default) | float32 matrix | exact cosine over every candidate |
| `int8` (C++) | int8 + one scale per vector | int8 dot products pick `k × 4` candidates, which are then ranked by exact cosine |

Both return exact final scores. The int8 backend can only miss a result when
quantization pushes a true top-k vector below the oversampled candidate cut
(`int8_oversample`, default 4). In the benchmark below that never happened.

## MCP server for AI agents

```bash
claude mcp add deltarag -- deltarag-mcp --db filings.sqlite            # read-only tools
claude mcp add deltarag -- deltarag-mcp --db filings.sqlite --allow-ingest
```

| Tool | What it does |
|---|---|
| `list_documents` | documents and their versions |
| `search` | semantic search over the latest, one or all versions |
| `new_since` | text added or edited after a version, with `first_seen` |
| `diff` | paragraph-level diff between two versions |
| `history` | when a passage or quote first appeared, every edit, and whether it's still there |
| `fact_timeline` | knowledge-graph facts with the versions they appear in |
| `stats` | corpus counters |
| `ingest` | add a version (only with `--allow-ingest`) |

`--embedder` must match the model the database was built with (`hash`,
`openai` or `hf`).

## Knowledge-graph facts

```python
def extract(text: str) -> list[tuple[str, str, str]]:
    ...  # e.g. ask an LLM for (subject, relation, object) triples

corpus = VersionedCorpus("kg.sqlite", embedder=emb, extractor=extract)
corpus.ingest("acme", 2024, text)          # extract() runs only on paragraphs it hasn't seen

corpus.facts(subject="Acme Corp")          # facts in the latest version, with sources
corpus.fact_timeline("acme")               # first_seen, last_seen, in_latest for every fact
```

## How ingest stays consistent

Embedding and extraction are slow, paid API calls, so they can't run inside one
database transaction. deltarag uses a small commit protocol instead:

1. **Pending.** In one transaction, the version is recorded as `pending` with
   its paragraphs. Search ignores pending versions.
2. **Work.** Only texts without an embedding (or without extracted facts) are
   sent out. Each batch is committed as it finishes.
3. **Commit.** In one transaction, the diff is stored, cached answers citing
   changed paragraphs are deleted, and the version becomes `committed`.

On open, leftover `pending` versions are finished, skipping the work already
saved (`recover="forward"`, the default), or discarded (`recover="back"`).
Re-ingesting a committed version with the same content is a no-op. With
different content it raises `VersionExistsError`.

`tests/test_crash.py` kills a child process at eight points across this
sequence, reopens the database, and checks that the result is identical to a
clean run, including that no text was embedded twice.

## Benchmarks

### Synthetic (reproducible)

`python benchmarks/synthetic.py` generates 30 companies × 6 years of reports
(250 paragraphs each, 20 of them shared boilerplate). Each year 6% of paragraphs
are edited, 3% removed and 5% added. The generator knows the true change of
every paragraph, so diff accuracy can be scored.

| Metric | Value |
|---|---|
| Paragraphs ingested | 47,051 |
| Texts embedded by deltarag | 10,947 |
| Embedding calls saved | 76.7% |
| Diff: modified precision / recall | 100.0% / 100.0% |
| Diff: new precision / recall | 100.0% / 100.0% |
| Same questions re-asked after a yearly update, answered from cache | 50.5% of 1,500 |
| Cached answers served on outdated text | 0 |
| Duplicate slots in a plain vector store's top-10 (all versions) | 71.5% |
| Search over 8,175 latest passages, p50 / p95 | 0.4 / 0.5 ms |

These numbers follow from the chosen change rates, and synthetic edits are
cleaner than real ones. Treat them as a demonstration of the mechanism, not a
claim about real documents.

### Search backends

`python benchmarks/backends.py` runs on synthetic clustered 384-dimensional
vectors (200 queries, k = 10), on an Apple M-series laptop:

| Passages | Backend | Index memory | Search p50 / p95 | Top-10 same as exact |
|---|---|---|---|---|
| 50,000 | NumPy | 146.5 MiB | 1.48 / 1.68 ms | 100% |
| 50,000 | C++ int8 | 18.5 MiB | 1.02 / 1.17 ms | 100% |
| 200,000 | NumPy | 585.9 MiB | 5.42 / 6.01 ms | 100% |
| 200,000 | C++ int8 | 74.0 MiB | 3.45 / 3.91 ms | 100% |

NumPy memory includes the cached per-scope copy of the matrix. The int8 backend
indexes rows in place, so it needs no copy.

### Real documents: SEC 10-K filings

Six consecutive annual reports each for Apple, Microsoft, NVIDIA and JPMorgan
Chase (24 filings, 28,869 paragraphs), from SEC EDGAR. Full results are in
[benchmarks/edgar.md](benchmarks/edgar.md).

| Metric | Value |
|---|---|
| Embedding calls saved, all 24 filings | 39.5% (17,468 of 28,869 paragraphs embedded) |
| Embedding calls saved per yearly update | 46.7% |
| Paragraphs unchanged / modified / new year over year | 44.5% / 24.5% / 31.0% |
| Ingest time, including download and parsing | 99.6 s |

Real filings change more than the synthetic benchmark assumes: a quarter of
paragraphs are lightly edited each year, often only their dates and figures.
To reproduce:

```bash
export SEC_USER_AGENT="Your Name your.email@example.com"   # required by the SEC
python examples/edgar_10k.py AAPL MSFT NVDA JPM --years 6
```

## Limitations

- Versions of a document must be ingested oldest first. Each is diffed against
  the previous one.
- Both backends scan every candidate, so search cost grows linearly with corpus
  size (about 3.5 ms at 200k passages with int8). A graph index such as HNSW
  would be needed for tens of millions of passages.
- Use one process per database file. Each `VersionedCorpus` caches embeddings
  in memory, so it won't see versions committed by another process until it is
  reopened. Threads within one process are fine.
- Paragraph matching is lexical (word sets). A paragraph that was completely
  reworded shows up as removed plus new.
- With `cache_key="content"` (the default), a cached answer is reused when the
  question and evidence text are identical, even if the evidence now carries a
  newer version label. Use `cache_key="prompt"` to key on the full prompt.

## Related work

LangChain's indexing API skips re-embedding unchanged documents by hash, and
LightRAG caches LLM extraction calls. deltarag works at paragraph level instead
of document level, and uses each diff to update everything downstream:
embeddings, facts, the answer cache and history queries.

## Development

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
```

## License

MIT
