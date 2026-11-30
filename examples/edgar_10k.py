"""Ingest several years of SEC 10-K filings and measure what deltarag saves.

The SEC asks automated clients to identify themselves with a name and contact
email (https://www.sec.gov/os/accessing-edgar-data). Set it first:

    export SEC_USER_AGENT="Your Name your.email@example.com"
    python examples/edgar_10k.py AAPL MSFT NVDA --years 6

Downloads are cached in data/edgar/, so later runs make no requests. Requests
are spaced out to stay well under the SEC's 10-requests-per-second limit.

By default it embeds with deltarag's HashEmbedder (free, offline). To use a real
model, pass --embedder openai (needs langchain-openai and OPENAI_API_KEY) or
--embedder hf (needs langchain-huggingface and sentence-transformers).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

from deltarag import HashEmbedder, VersionedCorpus
from deltarag.loaders import html_to_paragraphs

CACHE = Path("data/edgar")
_last_request = 0.0


def fetch(url: str) -> bytes:
    path = CACHE / url.split("://", 1)[1].replace("/", "_")
    if path.exists():
        return path.read_bytes()
    agent = os.environ.get("SEC_USER_AGENT")
    if not agent:
        sys.exit("Set SEC_USER_AGENT to 'Your Name your.email@example.com' (SEC requirement).")
    global _last_request
    wait = 0.25 - (time.time() - _last_request)
    if wait > 0:
        time.sleep(wait)
    req = urllib.request.Request(url, headers={"User-Agent": agent, "Accept-Encoding": "identity"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    _last_request = time.time()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def ticker_to_cik(ticker: str) -> int:
    if ticker.upper().removeprefix("CIK").isdigit():  # a CIK number can be passed directly
        return int(ticker.upper().removeprefix("CIK"))
    table = json.loads(fetch("https://www.sec.gov/files/company_tickers.json"))
    for row in table.values():
        if row["ticker"].upper() == ticker.upper():
            return int(row["cik_str"])
    raise SystemExit(f"unknown ticker {ticker}")


def annual_reports(cik: int) -> list[tuple[str, str]]:
    """(fiscal period end date, document URL) for each original 10-K, oldest first."""
    sub = json.loads(fetch(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))
    pages = [sub["filings"]["recent"]]
    for extra in sub["filings"].get("files", []):
        pages.append(json.loads(fetch(f"https://data.sec.gov/submissions/{extra['name']}")))
    seen: dict[str, str] = {}
    for page in pages:
        for form, acc, doc, period in zip(
            page["form"], page["accessionNumber"], page["primaryDocument"], page["reportDate"]
        ):
            if form != "10-K" or not doc or not period:
                continue
            url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{doc}"
            seen.setdefault(period, url)
    return sorted(seen.items())


def make_embedder(name: str):
    if name == "hash":
        return HashEmbedder(dim=384)
    if name == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model="text-embedding-3-small")
    if name == "hf":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    raise SystemExit(f"unknown embedder {name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tickers", nargs="+")
    ap.add_argument("--years", type=int, default=6)
    ap.add_argument("--db", default="data/edgar.sqlite")
    ap.add_argument("--embedder", default="hash", choices=["hash", "openai", "hf"])
    ap.add_argument("--query", default="artificial intelligence regulation")
    args = ap.parse_args()

    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    corpus = VersionedCorpus(args.db, embedder=make_embedder(args.embedder))
    naive = 0
    t0 = time.time()
    for ticker in args.tickers:
        cik = ticker_to_cik(ticker)
        reports = annual_reports(cik)[-args.years :]
        if not reports:
            print(
                f"{ticker.upper():6} no 10-K filings under CIK {cik}. If the ticker moved to a new "
                f"registrant, pass the old CIK instead (for example CIK34088 for Exxon Mobil Corp)."
            )
            continue
        for period, url in reports:
            year = int(period[:4])
            paras = html_to_paragraphs(fetch(url).decode("utf-8", errors="replace"))
            r = corpus.ingest(ticker.upper(), year, paras, metadata={"url": url, "period": period})
            naive += r.paragraphs
            print(
                f"{ticker.upper():6} {year}  paragraphs={r.paragraphs:5}  embedded={r.embedded:5}  "
                f"reused={r.reused:5}  {r.changes}"
            )

    s = corpus.stats()
    saved = 1 - s["texts_embedded"] / naive if naive else 0.0
    print()
    print(f"paragraphs ingested:        {naive}")
    print(f"texts sent to the embedder: {s['texts_embedded']}  ({saved:.1%} fewer than embedding every paragraph)")
    print(f"distinct texts stored:      {s['distinct_texts']}")
    print(f"time:                       {time.time() - t0:.1f} s")

    for ticker in args.tickers:
        versions = corpus.versions(ticker.upper())
        if len(versions) < 2:
            continue
        print(f"\nNew in {ticker.upper()} since {versions[0]}, closest to {args.query!r}:")
        for c in corpus.new_since(ticker.upper(), versions[0], args.query, k=3):
            print(f"  [{c.status}, first seen {c.first_seen}] {c.text[:160]}...")


if __name__ == "__main__":
    main()
