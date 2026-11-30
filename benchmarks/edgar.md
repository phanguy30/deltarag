# Real documents: SEC 10-K filings

Six consecutive annual reports (10-K) each for Apple, Microsoft, NVIDIA and
JPMorgan Chase, downloaded from SEC EDGAR and split into prose paragraphs by
`deltarag.loaders.html_to_paragraphs`. Run on 2026-11-30 with:

```bash
SEC_USER_AGENT="Your Name your.email@example.com" \
  python examples/edgar_10k.py AAPL MSFT NVDA JPM --years 6
```

## Embedding calls

| Company | Fiscal years | Paragraphs | Embedded | Saved |
|---|---|---|---|---|
| Apple | 2021–2026 | 2,574 | 1,532 | 40.5% |
| Microsoft | 2021–2026 | 3,962 | 2,143 | 45.9% |
| NVIDIA | 2021–2026 | 3,932 | 2,739 | 30.3% |
| JPMorgan Chase | 2020–2025 | 18,401 | 11,054 | 39.9% |
| **Total** | | **28,869** | **17,468** | **39.5%** |

The first filing of each company has to be embedded in full. Across the 20
yearly updates after that, deltarag embedded 12,795 of 24,003 paragraphs, so
**46.7% of embedding calls were saved on each yearly update**.

## What changes from one year to the next

Over the 20 yearly updates, paragraphs were classified against the previous
year's filing:

| Status | Paragraphs | Share |
|---|---|---|
| unchanged | 10,679 | 44.5% |
| modified (Jaccard ≥ 0.8) | 5,884 | 24.5% |
| new | 7,440 | 31.0% |

Many "modified" paragraphs differ only in years and figures, for example
"fiscal 2024" becoming "fiscal 2025". They still have to be re-embedded,
because their text changed.

## Example: new since the first year

`new_since("AAPL", 2021, "artificial intelligence regulation")` returned three
paragraphs, all first seen in the fiscal 2026 filing. They cover the divergent
and rapidly evolving legal and regulatory frameworks for artificial
intelligence, competition in AI development, and AI-driven cybersecurity risks.

This run used the offline `HashEmbedder`, which matches words, not meaning.
For Microsoft, NVIDIA and JPMorgan the same query ranked tax-law paragraphs
first, because they share the words "laws" and "regulation". Use a real
embedding model (`--embedder hf` or `--embedder openai`) for semantic ranking.
The savings figures above don't depend on the embedder: they count distinct
paragraph texts.

## Notes

- Ingesting all 24 filings took 99.6 s on a laptop. That includes downloading
  and parsing; downloads are cached in `data/edgar/` for reruns.
- The ticker XOM now belongs to a new holding company, ExxonMobil Holdings
  Corp, which hadn't filed a 10-K yet, so it was skipped. Pass `CIK34088` for
  Exxon Mobil Corp's own filings.
