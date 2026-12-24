import pytest
from fakes import FakeStore, make_page

from pdf_rag.ingest import index_chunks, load_pages, split_pages


def test_split_respects_chunk_size_and_keeps_all_text(pages):
    chunks = split_pages(pages, chunk_size=100, chunk_overlap=0)
    assert len(chunks) > len(pages)
    assert all(len(chunk.page_content) <= 100 for chunk in chunks)
    for page in pages:
        index = page.metadata["page"]
        words = [
            word
            for chunk in chunks
            if chunk.metadata["page"] == index
            for word in chunk.page_content.split()
        ]
        assert words == page.page_content.split()


def test_chunks_get_one_based_page_numbers(pages):
    chunks = split_pages(pages, chunk_size=100)
    assert {chunk.metadata["page"] for chunk in chunks} == {0, 1, 2}
    assert all(chunk.metadata["page_number"] == chunk.metadata["page"] + 1 for chunk in chunks)
    assert chunks[0].metadata["page_number"] == 1
    assert chunks[-1].metadata["page_number"] == 3
    # The loader's page documents are not modified.
    assert all("page_number" not in page.metadata for page in pages)


def test_chunk_without_page_metadata_gets_no_page_number():
    page = make_page(0, "text without a page index")
    del page.metadata["page"]
    assert "page_number" not in split_pages([page])[0].metadata


def test_all_pages_are_used_by_default(pages):
    chunks = split_pages(pages, chunk_size=100)
    assert {chunk.metadata["page_number"] for chunk in chunks} == {1, 2, 3}


def test_max_pages_limits_the_pages_that_are_split(pages):
    chunks = split_pages(pages, chunk_size=100, max_pages=2)
    assert {chunk.metadata["page_number"] for chunk in chunks} == {1, 2}


def test_load_pages_missing_file_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Put your own PDF there"):
        load_pages(tmp_path / "absent.pdf")


def test_load_pages_uses_the_given_loader(tmp_path, pages):
    pdf = tmp_path / "book.pdf"
    pdf.write_bytes(b"%PDF-1.4 placeholder, never parsed by the fake loader")
    opened = []

    class FakeLoader:
        def __init__(self, path):
            opened.append(path)

        def load(self):
            return pages

    assert load_pages(pdf, loader_factory=FakeLoader) == pages
    assert opened == [str(pdf)]


def test_index_chunks_writes_every_chunk_with_a_unique_id(pages):
    chunks = split_pages(pages, chunk_size=100)
    store = FakeStore()
    assert index_chunks(chunks, store, batch_size=4) == len(chunks)
    assert len(store.documents) == len(chunks)
    assert list(store.documents.values()) == chunks
    assert sum(store.batch_sizes) == len(chunks)
    assert max(store.batch_sizes) <= 4


def test_ingesting_again_replaces_the_old_chunks(pages):
    store = FakeStore()
    index_chunks(split_pages(pages, chunk_size=100), store)
    second = split_pages(pages[:1], chunk_size=200)
    index_chunks(second, store)
    assert store.resets == 2
    assert list(store.documents.values()) == second


def test_index_chunks_refuses_an_empty_document():
    store = FakeStore()
    with pytest.raises(ValueError, match="No text chunks"):
        index_chunks([], store)
    assert store.resets == 0
