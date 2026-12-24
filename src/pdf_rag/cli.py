"""Ask one question in the terminal.

Usage: python -m pdf_rag.cli "What is supervised learning?" --config configs/default.yaml
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from pdf_rag.config import ConfigError, MissingAPIKeyError, load_config, load_env_file
from pdf_rag.rag import answer, format_sources, load_assistant


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Ask one question about the indexed PDF.")
    parser.add_argument("question", help="the question, in quotes")
    parser.add_argument("--config", default="configs/default.yaml", help="path to the YAML config")
    args = parser.parse_args(argv)

    load_env_file()
    try:
        config = load_config(args.config)
        retriever, llm = load_assistant(config)
        result = answer(args.question, retriever, llm)
    except (ConfigError, MissingAPIKeyError, FileNotFoundError) as exc:
        raise SystemExit(f"error: {exc}") from exc

    print(result.text)
    print("\nSources:")
    print(format_sources(result.pages))


if __name__ == "__main__":
    main()
