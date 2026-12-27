import sys
import types

from pdf_rag.components import FastEmbedTextEmbeddings, build_embeddings
from pdf_rag.config import Config


class Vector(list):
    """Stands in for a numpy array: FastEmbed yields arrays and the wrapper calls tolist()."""

    def tolist(self):
        return list(self)


CREATED = []


class FakeTextEmbedding:
    """Records how it was created and called, like fastembed.TextEmbedding."""

    def __init__(self, model_name, max_length):
        CREATED.append((model_name, max_length))
        self.calls = []

    def embed(self, texts, batch_size):
        self.calls.append(("embed", list(texts), batch_size))
        return (Vector([float(len(text)), 1.0]) for text in texts)

    def query_embed(self, text):
        self.calls.append(("query_embed", text))
        return iter([Vector([float(len(text)), 2.0])])


def test_documents_and_queries_use_the_matching_fastembed_methods():
    model = FakeTextEmbedding("m", 512)
    embeddings = FastEmbedTextEmbeddings("m", model=model)

    assert embeddings.embed_documents(["ab", "abcd"]) == [[2.0, 1.0], [4.0, 1.0]]
    assert embeddings.embed_query("abc") == [3.0, 2.0]
    assert model.calls == [("embed", ["ab", "abcd"], 256), ("query_embed", "abc")]


def test_build_embeddings_creates_the_configured_fastembed_model(monkeypatch):
    # FastEmbed 0.10.0 was rejected by langchain-community's string version check;
    # the wrapper must not check versions at all.
    fake_module = types.ModuleType("fastembed")
    fake_module.TextEmbedding = FakeTextEmbedding
    fake_module.__version__ = "0.10.0"
    monkeypatch.setitem(sys.modules, "fastembed", fake_module)
    CREATED.clear()

    embeddings = build_embeddings(Config())

    assert isinstance(embeddings, FastEmbedTextEmbeddings)
    assert CREATED == [("thenlper/gte-large", 512)]
    assert embeddings.embed_query("hello") == [5.0, 2.0]
