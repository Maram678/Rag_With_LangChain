"""Fakes that stand in for the vector store, retriever and chat model.

Nothing here touches the network, an API key, an embedding model or a real PDF.
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda


class FakeRetriever:
    """Returns the same documents for every question and remembers what it was asked."""

    def __init__(self, documents):
        self.documents = list(documents)
        self.queries = []

    def invoke(self, question):
        self.queries.append(question)
        return list(self.documents)


class FakeStore:
    """In-memory stand-in for the Chroma wrapper, limited to the methods the code calls."""

    def __init__(self):
        self.documents = {}
        self.batch_sizes = []
        self.resets = 0
        self.retriever_options = None

    def reset_collection(self):
        self.resets += 1
        self.documents = {}

    def add_documents(self, documents, ids):
        assert len(documents) == len(ids)
        self.batch_sizes.append(len(documents))
        self.documents.update(zip(ids, documents))
        return list(ids)

    def as_retriever(self, **options):
        self.retriever_options = options
        return FakeRetriever(self.documents.values())


class FakeChatModel:
    """Records the messages it receives and replies with a fixed text."""

    def __init__(self, reply="A fixed reply."):
        self.reply = reply
        self.calls = []
        self.runnable = RunnableLambda(self._respond)

    def _respond(self, prompt_value):
        self.calls.append(prompt_value.to_messages())
        return AIMessage(content=self.reply)


def make_page(page_index, text):
    """A page document shaped like PyPDFLoader output: zero-based ``page`` metadata."""
    return Document(page_content=text, metadata={"source": "book.pdf", "page": page_index})


def make_chunk(page_number, text="some text"):
    """An indexed chunk carrying the one-based ``page_number`` added at ingest time."""
    return Document(
        page_content=text,
        metadata={"source": "book.pdf", "page": page_number - 1, "page_number": page_number},
    )
