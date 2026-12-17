# deltarag guide

Details behind the [README](../README.md).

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
