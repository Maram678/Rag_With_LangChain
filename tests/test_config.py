from pathlib import Path

import pytest

from pdf_rag.components import build_chat_model, open_vector_store
from pdf_rag.config import (
    API_KEY_ENV,
    Config,
    ConfigError,
    MissingAPIKeyError,
    get_api_key,
    load_config,
    load_env_file,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_defaults_keep_the_notebook_settings():
    config = Config()
    assert (config.chunk_size, config.chunk_overlap) == (1000, 0)
    assert config.embedding_model == "thenlper/gte-large"
    assert (config.search_type, config.k) == ("mmr", 2)
    assert config.llm_base_url == "https://openrouter.ai/api/v1"
    assert config.max_pages is None


def test_shipped_config_matches_the_dataclass_defaults():
    assert load_config(REPO_ROOT / "configs" / "default.yaml") == Config()


def test_load_config_without_path_uses_defaults():
    assert load_config() == Config()


def test_load_config_overrides_only_the_given_keys(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("max_pages: 50\nk: 4\npdf_path: docs/notes.pdf\n", encoding="utf-8")
    config = load_config(path)
    assert config.max_pages == 50
    assert config.k == 4
    assert config.pdf_path == "docs/notes.pdf"
    assert config.chunk_size == 1000


def test_load_config_rejects_unknown_keys(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("chunk_sise: 500\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="chunk_sise"):
        load_config(path)


@pytest.mark.parametrize(
    "text",
    [
        "chunk_size: 0",
        "chunk_size: 100\nchunk_overlap: 100",
        "search_type: keyword",
        "k: 0",
        "k: 30\nfetch_k: 20",
        "max_pages: 0",
        "chunk_size: big",
        "- just\n- a list",
    ],
)
def test_load_config_rejects_invalid_values(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text + "\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_load_config_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Config file not found"):
        load_config(tmp_path / "absent.yaml")


def test_load_env_file_reads_values_without_overriding(tmp_path):
    path = tmp_path / ".env"
    path.write_text(
        "# a comment\n\nOPENROUTER_API_KEY='from-file'\nexport OTHER=\"two words\"\nPLAIN=value\n",
        encoding="utf-8",
    )
    env = {"PLAIN": "already set"}
    added = load_env_file(path, env)
    assert env == {"PLAIN": "already set", "OPENROUTER_API_KEY": "from-file", "OTHER": "two words"}
    assert added == ["OPENROUTER_API_KEY", "OTHER"]


def test_load_env_file_missing_file_is_not_an_error(tmp_path):
    env = {}
    assert load_env_file(tmp_path / ".env", env) == []
    assert env == {}


def test_get_api_key_returns_the_value():
    assert get_api_key({API_KEY_ENV: "  test-value  "}) == "test-value"


@pytest.mark.parametrize("env", [{}, {API_KEY_ENV: ""}, {API_KEY_ENV: "   "}])
def test_get_api_key_missing_gives_a_clear_error(env):
    with pytest.raises(MissingAPIKeyError, match="OPENROUTER_API_KEY is not set") as excinfo:
        get_api_key(env)
    assert ".env" in str(excinfo.value)


def test_shipped_env_example_holds_no_key(tmp_path):
    env = {}
    load_env_file(REPO_ROOT / ".env.example", env)
    assert env == {API_KEY_ENV: ""}
    with pytest.raises(MissingAPIKeyError):
        get_api_key(env)


def test_build_chat_model_without_key_fails_before_any_client_is_created(monkeypatch):
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    with pytest.raises(MissingAPIKeyError, match="OPENROUTER_API_KEY"):
        build_chat_model(Config())


def test_open_vector_store_requires_an_existing_index_for_queries(tmp_path):
    config = Config(persist_dir=str(tmp_path / "no-index"))
    with pytest.raises(FileNotFoundError, match="pdf_rag.ingest"):
        open_vector_store(config, must_exist=True)
