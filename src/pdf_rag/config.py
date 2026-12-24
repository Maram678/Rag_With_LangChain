"""Settings, .env loading and API key lookup."""

from __future__ import annotations

import os
from collections.abc import MutableMapping
from dataclasses import dataclass, fields
from pathlib import Path

import yaml

API_KEY_ENV = "OPENROUTER_API_KEY"
SEARCH_TYPES = ("mmr", "similarity")


class ConfigError(ValueError):
    """Raised when a config file has an unknown key or an invalid value."""


class MissingAPIKeyError(RuntimeError):
    """Raised when the OpenRouter API key is not available in the environment."""


@dataclass(frozen=True)
class Config:
    """All paths and settings of the pipeline. Defaults mirror configs/default.yaml."""

    pdf_path: str = "data/document.pdf"
    persist_dir: str = "index/chroma"
    collection_name: str = "pdf_rag"
    max_pages: int | None = None
    chunk_size: int = 1000
    chunk_overlap: int = 0
    embedding_model: str = "thenlper/gte-large"
    search_type: str = "mmr"
    k: int = 2
    fetch_k: int = 20
    llm_model: str = "openai/gpt-oss-20b"
    llm_base_url: str = "https://openrouter.ai/api/v1"
    temperature: float | None = None

    def __post_init__(self) -> None:
        if self.max_pages is not None and self.max_pages < 1:
            raise ConfigError("max_pages must be null (all pages) or at least 1")
        if self.chunk_size < 1:
            raise ConfigError("chunk_size must be at least 1")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ConfigError("chunk_overlap must be at least 0 and smaller than chunk_size")
        if self.search_type not in SEARCH_TYPES:
            raise ConfigError(
                f"search_type must be one of {SEARCH_TYPES}, got {self.search_type!r}"
            )
        if self.k < 1:
            raise ConfigError("k must be at least 1")
        if self.fetch_k < self.k:
            raise ConfigError("fetch_k must be at least k")


def load_config(path: str | Path | None = None) -> Config:
    """Read a YAML config file. Keys left out keep their defaults; with no path, all defaults."""
    if path is None:
        return Config()
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    values = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(values, dict):
        raise ConfigError(f"{path} must contain a mapping of setting names to values")
    known = {field.name for field in fields(Config)}
    unknown = sorted(set(values) - known)
    if unknown:
        raise ConfigError(f"Unknown setting(s) in {path}: {', '.join(unknown)}")
    try:
        return Config(**values)
    except TypeError as exc:
        # A wrongly typed value (for example a string where a number is expected)
        # surfaces as a TypeError in the comparisons of __post_init__.
        raise ConfigError(f"Invalid value in {path}: {exc}") from exc


def load_env_file(
    path: str | Path = ".env", env: MutableMapping[str, str] | None = None
) -> list[str]:
    """Copy KEY=VALUE lines from a .env file into the environment.

    Variables that are already set are left alone, so a real environment variable always
    wins over the file. A missing file is not an error. Returns the names that were set.
    """
    env = os.environ if env is None else env
    path = Path(path)
    if not path.is_file():
        return []
    added = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if name and name not in env:
            env[name] = value
            added.append(name)
    return added


def get_api_key(env: MutableMapping[str, str] | None = None) -> str:
    """Return the OpenRouter key from the environment or explain how to provide it."""
    env = os.environ if env is None else env
    key = env.get(API_KEY_ENV, "").strip()
    if not key:
        raise MissingAPIKeyError(
            f"{API_KEY_ENV} is not set. Copy .env.example to .env and add your OpenRouter key, "
            f"or set the {API_KEY_ENV} environment variable."
        )
    return key
