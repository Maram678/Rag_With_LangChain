"""Build the vector index: load the PDF, split it into chunks, embed and persist them.

Usage: python -m pdf_rag.ingest --config configs/default.yaml
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from pdf_rag.components import open_vector_store
from pdf_rag.config import ConfigError, load_config

# Chunks are embedded and written in batches so that progress is visible on a long
# document and a single write stays far below Chroma's maximum batch size.
BATCH_SIZE = 256

NO_TEXT_MESSAGE = (
    "No text chunks to index. The PDF may be scanned images without a text layer, "
    "which would need OCR first."
)


def load_pages(pdf_path: str | Path, loader_factory: Callable[[str], Any] | None = None) -> list:
    """Load a PDF into one document per page. ``loader_factory`` defaults to PyPDFLoader."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"PDF not found: {path}. Put your own PDF there, set pdf_path in the config, "
            "or pass --pdf."
        )
    if loader_factory is None:
        from langchain_community.document_loaders import PyPDFLoader

        loader_factory = PyPDFLoader
    return loader_factory(str(path)).load()


def split_pages(
    pages: Sequence[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 0,
    max_pages: int | None = None,
) -> list[Document]:
    """Split pages into chunks and record a one-based ``page_number`` on each chunk.

    PyPDFLoader stores a zero-based ``page`` index. It is kept as it is, and the number a
    reader would see in a PDF viewer is added next to it.
    """
    selected = list(pages) if max_pages is None else list(pages[:max_pages])
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(selected)
    for chunk in chunks:
        page = chunk.metadata.get("page")
        if isinstance(page, int):
            chunk.metadata["page_number"] = page + 1
    return chunks


def index_chunks(chunks: Sequence[Document], store: Any, batch_size: int = BATCH_SIZE) -> int:
    """Replace the contents of ``store`` with ``chunks`` and return how many were written.

    The collection is emptied first, so running ingest again (for a new PDF or new chunk
    settings) never leaves old or duplicate chunks behind.
    """
    if not chunks:
        raise ValueError(NO_TEXT_MESSAGE)
    store.reset_collection()
    for start in range(0, len(chunks), batch_size):
        batch = list(chunks[start : start + batch_size])
        ids = [f"chunk-{start + offset:06d}" for offset in range(len(batch))]
        store.add_documents(batch, ids=ids)
        print(f"  embedded {start + len(batch)}/{len(chunks)} chunks", flush=True)
    return len(chunks)


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Index a PDF into a persistent Chroma store.")
    parser.add_argument("--config", default="configs/default.yaml", help="path to the YAML config")
    parser.add_argument("--pdf", help="PDF to index (overrides pdf_path in the config)")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        if args.pdf:
            config = replace(config, pdf_path=args.pdf)
        pages = load_pages(config.pdf_path)
        chunks = split_pages(pages, config.chunk_size, config.chunk_overlap, config.max_pages)
        used_pages = len(pages) if config.max_pages is None else min(len(pages), config.max_pages)
    except (ConfigError, FileNotFoundError) as exc:
        raise SystemExit(f"error: {exc}") from exc
    if not chunks:
        raise SystemExit(f"error: {NO_TEXT_MESSAGE}")
    print(f"Loaded {len(pages)} pages; split {used_pages} of them into {len(chunks)} chunks")
    count = index_chunks(chunks, open_vector_store(config))
    print(f"Indexed {count} chunks from {config.pdf_path} into {config.persist_dir}")


if __name__ == "__main__":
    main()
