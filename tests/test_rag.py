import pytest
from fakes import FakeChatModel, FakeRetriever, FakeStore, make_chunk, make_page
from langchain_core.messages import HumanMessage, SystemMessage

from pdf_rag.app import make_handler
from pdf_rag.config import Config
from pdf_rag.rag import (
    NO_CONTEXT_ANSWER,
    answer,
    build_prompt,
    build_retriever,
    extract_sources,
    format_context,
    format_sources,
    page_number,
)


def test_prompt_is_a_system_and_user_message_with_context_and_question():
    messages = build_prompt().format_messages(
        context="Decision trees split on attributes.", question="What is a decision tree?"
    )
    assert [type(message) for message in messages] == [SystemMessage, HumanMessage]
    assert "Decision trees split on attributes." in messages[0].content
    assert "I don't know" in messages[0].content
    assert messages[1].content == "What is a decision tree?"
    assert all("[INST]" not in message.content for message in messages)


def test_prompt_accepts_braces_in_the_retrieved_text():
    messages = build_prompt().format_messages(context="the set {x | x > 0}", question="q")
    assert "{x | x > 0}" in messages[0].content


def test_format_context_joins_chunks_with_blank_lines():
    assert format_context([make_chunk(1, "first"), make_chunk(2, "second")]) == "first\n\nsecond"


def test_sources_are_one_based_deduplicated_and_in_retrieval_order():
    documents = [make_chunk(15), make_chunk(2), make_chunk(15), make_chunk(7), make_chunk(2)]
    assert extract_sources(documents) == [15, 2, 7]


def test_page_number_falls_back_to_the_zero_based_loader_index():
    assert page_number(make_page(14, "text")) == 15
    assert extract_sources([make_page(14, "a"), make_page(1, "b")]) == [15, 2]


def test_chunks_without_any_page_are_left_out_of_the_sources():
    document = make_page(0, "text")
    document.metadata.clear()
    assert page_number(document) is None
    assert extract_sources([document, make_chunk(3)]) == [3]


def test_format_sources():
    assert format_sources([15, 2]) == "Page 15\nPage 2"
    assert format_sources([]) == "No pages retrieved"


def test_answer_sends_context_and_question_to_the_model():
    documents = [make_chunk(4, "Overfitting means fitting noise."), make_chunk(9, "Pruning helps.")]
    retriever = FakeRetriever(documents)
    model = FakeChatModel(reply="Overfitting is fitting noise in the training data.")

    result = answer("  What is overfitting?  ", retriever, model.runnable)

    assert result.text == "Overfitting is fitting noise in the training data."
    assert result.pages == [4, 9]
    assert result.documents == documents
    assert retriever.queries == ["What is overfitting?"]
    assert len(model.calls) == 1
    system, human = model.calls[0]
    assert "Overfitting means fitting noise.\n\nPruning helps." in system.content
    assert human.content == "What is overfitting?"


def test_answer_says_i_dont_know_when_nothing_is_retrieved():
    retriever = FakeRetriever([])
    model = FakeChatModel()

    result = answer("What is overfitting?", retriever, model.runnable)

    assert result.text == NO_CONTEXT_ANSWER == "I don't know."
    assert result.pages == []
    assert model.calls == []


@pytest.mark.parametrize("question", ["", "   ", None])
def test_answer_rejects_an_empty_question(question):
    retriever = FakeRetriever([make_chunk(1)])
    with pytest.raises(ValueError, match="empty"):
        answer(question, retriever, FakeChatModel().runnable)
    assert retriever.queries == []


def test_build_retriever_passes_the_configured_search_settings():
    store = FakeStore()
    build_retriever(store, Config())
    assert store.retriever_options == {
        "search_type": "mmr",
        "search_kwargs": {"k": 2, "fetch_k": 20},
    }


def test_build_retriever_with_a_larger_k_widens_the_mmr_pool():
    store = FakeStore()
    build_retriever(store, Config(), k=30)
    assert store.retriever_options["search_kwargs"] == {"k": 30, "fetch_k": 30}


def test_build_retriever_for_similarity_search_has_no_fetch_k():
    store = FakeStore()
    build_retriever(store, Config(search_type="similarity"), k=5)
    assert store.retriever_options == {"search_type": "similarity", "search_kwargs": {"k": 5}}


def test_ui_handler_returns_the_answer_and_its_pages():
    respond = make_handler(FakeRetriever([make_chunk(15), make_chunk(2)]), FakeChatModel().runnable)
    assert respond("What is machine learning?") == ("A fixed reply.", "Page 15\nPage 2")


def test_ui_handler_asks_for_a_question_when_the_box_is_empty():
    model = FakeChatModel()
    respond = make_handler(FakeRetriever([make_chunk(1)]), model.runnable)
    assert respond("  ") == ("Please enter a question.", "")
    assert model.calls == []
