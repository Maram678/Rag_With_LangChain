"""Retrieval evaluation: how often the expected page is among the retrieved chunks.

Usage: python -m pdf_rag.evaluate --questions eval/questions.json --config configs/default.yaml

The questions file is written by the user for their own PDF. It is a JSON list of
objects with a "question" and the one-based "expected_page" that contains the answer.
Only retrieval is measured, so no chat model or API key is needed.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pdf_rag.components import open_vector_store
from pdf_rag.config import ConfigError, load_config
from pdf_rag.rag import build_retriever, extract_sources


def load_questions(path: str | Path) -> list[dict]:
    """Read and validate the list of ``{"question", "expected_page"}`` objects."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Questions file not found: {path}")
    items = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path} must contain a non-empty JSON list")
    for position, item in enumerate(items, start=1):
        # An entry that is not an object has neither field and fails the first check.
        fields = item if isinstance(item, dict) else {}
        question = fields.get("question")
        page = fields.get("expected_page")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Entry {position} in {path} needs a non-empty 'question'")
        # bool is a subclass of int, and true is not a page number.
        if not isinstance(page, int) or isinstance(page, bool) or page < 1:
            raise ValueError(
                f"Entry {position} in {path} needs 'expected_page' as a one-based page number"
            )
    return items


def evaluate_retrieval(retriever: Any, questions: Sequence[dict]) -> list[dict]:
    """Retrieve for every question and mark a hit when the expected page was returned."""
    results = []
    for item in questions:
        pages = extract_sources(retriever.invoke(item["question"]))
        results.append(
            {
                "question": item["question"],
                "expected_page": item["expected_page"],
                "retrieved_pages": pages,
                "hit": item["expected_page"] in pages,
            }
        )
    return results


def hit_rate(results: Sequence[dict]) -> float:
    """Fraction of questions whose expected page was retrieved."""
    if not results:
        raise ValueError("Cannot compute a hit rate without any results")
    return sum(1 for result in results if result["hit"]) / len(results)


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Report the retrieval hit rate at k.")
    parser.add_argument("--questions", required=True, help="JSON file of question/page pairs")
    parser.add_argument("--config", default="configs/default.yaml", help="path to the YAML config")
    parser.add_argument("--k", type=int, help="chunks to retrieve (default: k from the config)")
    parser.add_argument("--output", help="optional path for the per-question results as JSON")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        questions = load_questions(args.questions)
        k = config.k if args.k is None else args.k
        if k < 1:
            raise ConfigError("--k must be at least 1")
    except (FileNotFoundError, ValueError) as exc:
        # ConfigError and a malformed JSON file are both ValueErrors.
        raise SystemExit(f"error: {exc}") from exc
    try:
        store = open_vector_store(config, must_exist=True)
    except FileNotFoundError as exc:
        raise SystemExit(f"error: {exc}") from exc
    retriever = build_retriever(store, config, k=k)

    results = evaluate_retrieval(retriever, questions)
    for result in results:
        status = "hit " if result["hit"] else "miss"
        print(
            f"{status} expected page {result['expected_page']}, "
            f"retrieved {result['retrieved_pages']}: {result['question']}"
        )
    hits = sum(1 for result in results if result["hit"])
    rate = hit_rate(results)
    print(f"Hit rate at k={k} ({config.search_type}): {hits}/{len(results)} = {rate:.3f}")

    if args.output:
        summary = {
            "k": k,
            "search_type": config.search_type,
            "questions": len(results),
            "hit_rate": rate,
            "results": results,
        }
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved results to {output}")


if __name__ == "__main__":
    main()
