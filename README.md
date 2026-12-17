# deltarag

**Version-aware RAG: only pay for what changed.**

Annual reports, contracts, policies and docs are mostly the same from one
version to the next, but most RAG pipelines re-embed every version from scratch
or overwrite the old one. deltarag diffs each new version paragraph by
paragraph, so it re-embeds, re-extracts and re-answers only the changed text,
and it keeps every version searchable.

## Impact

On six years of real SEC 10-K filings (Apple, Microsoft, NVIDIA and JPMorgan
Chase; 24 filings, 28,869 paragraphs):

- **47% fewer embedding calls on each yearly update**, 39.5% across all filings.
  [Details](benchmarks/edgar.md)
- **Questions no plain vector store can answer:** what's new since last year,
  what changed between two versions, and when a sentence first appeared.

On a controlled benchmark where every true change is known (47,051 paragraphs):

- **100% precision and recall** labelling paragraphs as new or modified.
- **50% of repeat questions answered from cache** after an update, with **0**
  answers served on outdated text. Edited evidence invalidates its cached answers.
- **71.5% of a plain vector store's top-10 results were duplicates** of the same
  paragraph from different years. deltarag returns each text once, with all its sources.

At 200,000 passages, the optional **C++ int8 search backend** uses **7.9× less
memory** than NumPy (74 MiB vs 586 MiB) and is **1.6× faster** (3.5 ms), with the
same top-10 results.

## Example

```python
from deltarag import VersionedCorpus
from langchain_openai import OpenAIEmbeddings  # or any LangChain Embeddings

corpus = VersionedCorpus("filings.sqlite", embedder=OpenAIEmbeddings())

corpus.ingest("AAPL-10K", 2023, text_2023)
corpus.ingest("AAPL-10K", 2024, text_2024)            # embeds only new and edited paragraphs

corpus.diff("AAPL-10K", 2023, 2024)                    # new / modified / removed paragraphs
corpus.new_since("AAPL-10K", 2023, "AI regulation")    # text added after 2023, ranked
corpus.history("subject to export controls")           # first seen, every edit, still there?
corpus.answer("What are the main supply risks?", llm)  # cached until its evidence changes
```

## What's inside

- **Paragraph diffing** by content hash, then word-set similarity for edited text.
- **Change-aware answer cache**, keyed on the question and the exact evidence.
- **Incremental knowledge graph**: an optional extractor runs only on new text,
  and every fact keeps its version history.
- **Crash-safe ingest**: a version stays hidden until fully processed. Tests
  kill the process at 8 points and check that no paid embedding is repeated.
- **Integrations**: a LangChain retriever and LLM cache, plus an MCP server so
  Claude and other agents can query document versions directly.
- **Storage**: one SQLite file, and the core needs only NumPy.

## Install

```bash
pip install -e ".[langchain,mcp]"   # from a clone; Python 3.10+
python examples/quickstart.py
```

The C++ backend builds automatically when a C++17 compiler is available.

## Learn more

- [Guide](docs/guide.md): LangChain, MCP tools, search backends, knowledge
  graph, ingest protocol, limitations
- [SEC 10-K benchmark](benchmarks/edgar.md), [synthetic benchmark](benchmarks/results.md),
  [backend benchmark](benchmarks/backends.md)

```bash
.venv/bin/python -m pytest   # 88 tests
```

MIT License
