"""Ingest, retrieve and answer through real LangChain interfaces, with offline stand-ins.

LangChain's in-memory vector store and deterministic fake embeddings replace Chroma and
FastEmbed, and a fake chat model replaces OpenRouter. This checks that the pieces fit
together. It says nothing about retrieval or answer quality.
"""

from fakes import FakeChatModel
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.vectorstores import InMemoryVectorStore

from pdf_rag.config import Config
from pdf_rag.evaluate import evaluate_retrieval, hit_rate
from pdf_rag.ingest import index_chunks, split_pages
from pdf_rag.rag import answer, build_retriever


class ResettableStore(InMemoryVectorStore):
    """Adds the one method the ingest step uses that the in-memory store lacks."""

    def reset_collection(self):
        self.store.clear()


def make_store():
    return ResettableStore(DeterministicFakeEmbedding(size=32))


def test_ingest_then_answer_with_mmr_retrieval(pages):
    config = Config()
    store = make_store()
    chunks = split_pages(pages, chunk_size=100, chunk_overlap=config.chunk_overlap)
    index_chunks(chunks, store)
    model = FakeChatModel(reply="An answer built from the context.")

    result = answer(
        "What does the second page say?", build_retriever(store, config), model.runnable
    )

    assert result.text == "An answer built from the context."
    assert len(result.documents) == config.k
    assert result.pages
    assert set(result.pages) <= {1, 2, 3}
    system, human = model.calls[0]
    assert all(document.page_content in system.content for document in result.documents)
    assert human.content == "What does the second page say?"


def test_ingesting_twice_does_not_duplicate_chunks(pages):
    store = make_store()
    chunks = split_pages(pages, chunk_size=100)
    index_chunks(chunks, store)
    index_chunks(chunks, store)
    assert len(store.store) == len(chunks)


def test_evaluation_runs_against_a_real_retriever(pages):
    store = make_store()
    chunks = split_pages(pages, chunk_size=100)
    index_chunks(chunks, store)
    # Asking for every chunk guarantees a hit, which keeps the test independent of the
    # meaningless similarity scores of the fake embeddings.
    retriever = build_retriever(store, Config(search_type="similarity"), k=len(chunks))

    results = evaluate_retrieval(retriever, [{"question": "anything", "expected_page": 2}])

    assert results[0]["retrieved_pages"] and set(results[0]["retrieved_pages"]) == {1, 2, 3}
    assert hit_rate(results) == 1.0
