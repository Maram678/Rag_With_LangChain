"""Factories for the real embedding model, vector store and chat model.

The heavy libraries are imported inside the functions so that the rest of the package
(and the tests, which pass in simple fakes) can be imported without them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pdf_rag.config import Config, get_api_key


def build_embeddings(config: Config) -> Any:
    """Create the FastEmbed embedding model. The first call downloads the model files."""
    from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

    return FastEmbedEmbeddings(model_name=config.embedding_model)


def open_vector_store(config: Config, embeddings: Any = None, must_exist: bool = False) -> Any:
    """Open the persistent Chroma collection, creating it unless ``must_exist`` is set."""
    persist_dir = Path(config.persist_dir)
    if must_exist and not persist_dir.is_dir():
        raise FileNotFoundError(
            f"No index found at {persist_dir}. Build it first with "
            "`python -m pdf_rag.ingest --config configs/default.yaml`."
        )
    from langchain_chroma import Chroma

    return Chroma(
        collection_name=config.collection_name,
        embedding_function=embeddings if embeddings is not None else build_embeddings(config),
        persist_directory=str(persist_dir),
    )


def build_chat_model(config: Config, api_key: str | None = None) -> Any:
    """Create the chat model that talks to OpenRouter's OpenAI-compatible endpoint."""
    # Look the key up before importing the client so a missing key fails fast and clearly.
    api_key = api_key or get_api_key()
    from langchain_openai import ChatOpenAI

    options: dict[str, Any] = {
        "model": config.llm_model,
        "base_url": config.llm_base_url,
        "api_key": api_key,
    }
    if config.temperature is not None:
        options["temperature"] = config.temperature
    return ChatOpenAI(**options)
