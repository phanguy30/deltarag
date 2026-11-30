import pytest

from deltarag import HashEmbedder, VersionedCorpus

BOILERPLATE = (
    "This annual report contains forward-looking statements that involve risks and uncertainties. "
    "Actual results may differ materially from those described in these statements."
)

V2022 = [
    BOILERPLATE,
    "Acme Corp designs and sells industrial sensors to manufacturers in North America and Europe. "
    "Our largest customers are automotive and aerospace companies.",
    "We depend on a small number of suppliers in Asia for semiconductor components, and any disruption "
    "to their operations could delay our shipments and reduce our revenue.",
    "Revenue for the year was 410 million dollars, an increase of 6 percent compared with the prior year, "
    "driven by higher demand from automotive customers.",
    "Our board of directors has seven members, five of whom are independent under exchange listing rules.",
]

V2023 = [
    BOILERPLATE,
    "Acme Corp designs and sells industrial sensors to manufacturers in North America and Europe. "
    "Our largest customers are automotive and aerospace companies.",
    "We depend on a small number of suppliers in Asia for semiconductor components, and any disruption "
    "to their operations could delay our shipments and materially reduce our revenue.",
    "Revenue for the year was 455 million dollars, an increase of 11 percent compared with the prior year, "
    "driven by higher demand from automotive customers.",
    "New regulation of artificial intelligence in the European Union may require us to change how our "
    "sensor analytics software is developed and sold.",
]

V2024 = [
    BOILERPLATE,
    "Acme Corp designs and sells industrial sensors to manufacturers in North America, Europe and Japan. "
    "Our largest customers are automotive and aerospace companies.",
    "We depend on a small number of suppliers in Asia for semiconductor components, and any disruption "
    "to their operations could delay our shipments and materially reduce our revenue.",
    "New regulation of artificial intelligence in the European Union may require us to change how our "
    "sensor analytics software is developed and sold.",
    "We completed the acquisition of Beta Robotics, a maker of warehouse robots, for 120 million dollars.",
    "Cybersecurity incidents at our cloud providers could expose customer data and harm our reputation.",
]


@pytest.fixture
def embedder():
    return HashEmbedder()


def _int8_available():
    try:
        import deltarag._int8  # noqa: F401
    except ImportError:
        return False
    return True


BACKENDS = ["numpy", pytest.param("int8", marks=pytest.mark.skipif(not _int8_available(), reason="C++ extension not built"))]


@pytest.fixture(params=BACKENDS)
def corpus(request, embedder):
    c = VersionedCorpus(embedder=embedder, backend=request.param)
    yield c
    c.close()


@pytest.fixture
def acme(corpus):
    corpus.ingest("acme", 2022, V2022)
    corpus.ingest("acme", 2023, V2023)
    corpus.ingest("acme", 2024, V2024)
    return corpus
