import pytest

pytest.importorskip("langchain_core")

from langchain_core.globals import set_llm_cache  # noqa: E402
from langchain_core.language_models.fake import FakeListLLM  # noqa: E402
from langchain_core.language_models.fake_chat_models import FakeListChatModel  # noqa: E402

from deltarag.langchain import DeltaRagLLMCache, DeltaRagRetriever  # noqa: E402


def test_retriever_latest(acme):
    docs = DeltaRagRetriever(corpus=acme, k=2).invoke("semiconductor suppliers in Asia")
    assert "suppliers in Asia" in docs[0].page_content
    md = docs[0].metadata
    assert md["doc_id"] == "acme" and md["version"] == 2024 and md["status"] == "unchanged"
    assert md["content_hash"] == docs[0].id


def test_retriever_new_since(acme):
    r = DeltaRagRetriever(corpus=acme, mode="new_since", since=2022, k=1)
    (doc,) = r.invoke("warehouse robots acquisition")
    assert "Beta Robotics" in doc.page_content
    assert doc.metadata["first_seen"] == 2024 and doc.metadata["status"] == "new"


def test_retriever_version_mode(acme):
    docs = DeltaRagRetriever(corpus=acme, mode="version", version=2022, k=1).invoke("board of directors")
    assert "board of directors" in docs[0].page_content
    with pytest.raises(ValueError):
        DeltaRagRetriever(corpus=acme, mode="version").invoke("x")


@pytest.fixture
def llm_cache(corpus):
    set_llm_cache(DeltaRagLLMCache(corpus))
    yield corpus
    set_llm_cache(None)


def test_llm_cache_text_model(llm_cache):
    llm = FakeListLLM(responses=["first", "second"])
    assert llm.invoke("prompt") == "first"
    assert llm.invoke("prompt") == "first"
    assert llm.invoke("other prompt") == "second"
    assert llm_cache.stats()["cache_hits"] == 1


def test_llm_cache_chat_model(llm_cache):
    chat = FakeListChatModel(responses=["hello", "world"])
    a = chat.invoke("hi")
    b = chat.invoke("hi")
    assert a.content == b.content == "hello"
    assert type(b).__name__ == "AIMessage"
