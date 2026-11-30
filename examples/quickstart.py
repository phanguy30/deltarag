"""deltarag in two minutes: three versions of a short annual report."""

from deltarag import HashEmbedder, VersionedCorpus

V2022 = """
Acme Corp designs and sells industrial sensors to manufacturers in North America and Europe.

We depend on a small number of suppliers in Asia for semiconductor components, and any disruption to their operations could delay our shipments.

Our board of directors has seven members, five of whom are independent.
"""

V2023 = """
Acme Corp designs and sells industrial sensors to manufacturers in North America and Europe.

We depend on a small number of suppliers in Asia for semiconductor components, and any disruption to their operations could delay our shipments and materially reduce our revenue.

New regulation of artificial intelligence in the European Union may require us to change how our sensor analytics software is developed and sold.
"""

V2024 = """
Acme Corp designs and sells industrial sensors to manufacturers in North America and Europe.

We depend on a small number of suppliers in Asia for semiconductor components, and any disruption to their operations could delay our shipments and materially reduce our revenue.

New regulation of artificial intelligence in the European Union may require us to change how our sensor analytics software is developed and sold.

We completed the acquisition of Beta Robotics, a maker of warehouse robots, for 120 million dollars.
"""


def main() -> None:
    # Any LangChain Embeddings object works here, e.g. OpenAIEmbeddings().
    corpus = VersionedCorpus("quickstart.sqlite", embedder=HashEmbedder())

    for year, text in ((2022, V2022), (2023, V2023), (2024, V2024)):
        r = corpus.ingest("acme-10k", year, text)
        print(f"{year}: {r.paragraphs} paragraphs, embedded {r.embedded}, reused {r.reused}, {r.changes}")

    print("\nWhat changed from 2022 to 2023?")
    d = corpus.diff("acme-10k", 2022, 2023)
    for c in d.changes:
        if c.status == "modified":
            print(f"  modified ({c.similarity:.2f} similar): {c.text}")
        elif c.status == "new":
            print(f"  new:      {c.text}")
        elif c.status == "removed":
            print(f"  removed:  {c.old_text}")

    print("\nWhat's new since 2022 about regulation?")
    for c in corpus.new_since("acme-10k", 2022, "regulation", k=2):
        print(f"  [{c.status}, first seen {c.first_seen}] {c.text}")

    print("\nHistory of the supplier risk paragraph:")
    (h,) = corpus.history("We depend on a small number of suppliers in Asia for semiconductor components")
    for step in h.steps:
        print(f"  {step.version}: {step.status}")

    print("\nAsk a question (the LLM here is a stand-in function):")

    def llm(prompt: str) -> str:
        return "Acme depends on a few Asian semiconductor suppliers [1]."

    a1 = corpus.answer("Who are Acme's key suppliers?", llm)
    a2 = corpus.answer("Who are Acme's key suppliers?", llm)
    print(f"  first call cached={a1.cached}, second call cached={a2.cached}")
    print(f"  stats: {corpus.stats()}")
    corpus.close()


if __name__ == "__main__":
    main()
