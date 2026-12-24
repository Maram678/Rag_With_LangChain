"""Retrieve chunks, prompt the chat model and report which pages the context came from."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from pdf_rag.components import build_chat_model, open_vector_store
from pdf_rag.config import Config

# The instructions are the ones from the original notebook, written as a system message
# instead of Mistral-style [INST] tags. The retrieved text follows them and the user's
# question is sent as its own message.
SYSTEM_PROMPT = (
    "You are an AI Assistant that follows instructions extremely well. "
    "Please be truthful and give direct answers. "
    "Please tell 'I don't know' if user query is not in CONTEXT.\n\n"
    "CONTEXT: {context}"
)

NO_CONTEXT_ANSWER = "I don't know."


@dataclass
class Answer:
    """The model's reply, the one-based pages it was grounded on and the retrieved chunks."""

    text: str
    pages: list[int] = field(default_factory=list)
    documents: list[Document] = field(default_factory=list)


def build_prompt() -> ChatPromptTemplate:
    """System message with the instructions and context, then the question as the user turn."""
    return ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "{question}")])


def build_chain(llm: Any) -> Any:
    """Prompt, chat model and string output parser composed as in the original notebook."""
    return build_prompt() | llm | StrOutputParser()


def build_retriever(store: Any, config: Config, k: int | None = None) -> Any:
    """Create the retriever from the config. ``k`` overrides ``config.k`` for evaluation."""
    k = config.k if k is None else k
    search_kwargs = {"k": k}
    if config.search_type == "mmr":
        # MMR picks k results out of fetch_k candidates, so the pool can never be smaller.
        search_kwargs["fetch_k"] = max(config.fetch_k, k)
    return store.as_retriever(search_type=config.search_type, search_kwargs=search_kwargs)


def format_context(documents: Sequence[Document]) -> str:
    """Join the retrieved chunks into the context block of the prompt."""
    return "\n\n".join(document.page_content for document in documents)


def page_number(document: Document) -> int | None:
    """One-based page of a chunk, or None when the loader did not record a page."""
    number = document.metadata.get("page_number")
    if isinstance(number, int):
        return number
    # Chunks indexed without page_number still carry PyPDFLoader's zero-based index.
    page = document.metadata.get("page")
    return page + 1 if isinstance(page, int) else None


def extract_sources(documents: Sequence[Document]) -> list[int]:
    """One-based page numbers of the chunks, without repeats, in retrieval order."""
    pages: list[int] = []
    for document in documents:
        number = page_number(document)
        if number is not None and number not in pages:
            pages.append(number)
    return pages


def format_sources(pages: Sequence[int]) -> str:
    """Render page numbers one per line for the terminal and the UI."""
    if not pages:
        return "No pages retrieved"
    return "\n".join(f"Page {number}" for number in pages)


def answer(question: str, retriever: Any, llm: Any) -> Answer:
    """Answer one question from the retrieved context and list the pages that were used.

    The pages are those of the chunks given to the model. They are not citations checked
    against the reply.
    """
    question = question.strip() if question else ""
    if not question:
        raise ValueError("The question is empty")
    documents = list(retriever.invoke(question))
    if not documents:
        # With no context the prompt could only produce an ungrounded reply, so the model
        # is not called at all.
        return Answer(text=NO_CONTEXT_ANSWER)
    text = build_chain(llm).invoke({"context": format_context(documents), "question": question})
    return Answer(text=text, pages=extract_sources(documents), documents=documents)


def load_assistant(config: Config) -> tuple[Any, Any]:
    """Open the persisted index and the chat model; returns ``(retriever, llm)``."""
    # The chat model comes first so a missing API key is reported before the embedding
    # model is loaded.
    llm = build_chat_model(config)
    store = open_vector_store(config, must_exist=True)
    return build_retriever(store, config), llm
