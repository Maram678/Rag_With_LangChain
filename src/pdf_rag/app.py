"""Gradio interface for asking questions about the indexed PDF.

Usage: python -m pdf_rag.app --config configs/default.yaml
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from typing import Any

from pdf_rag.config import ConfigError, MissingAPIKeyError, load_config, load_env_file
from pdf_rag.rag import answer, format_sources, load_assistant

TITLE = "PDF Question Answering Assistant"
DESCRIPTION = (
    f"# {TITLE}\n"
    "Ask a question about the indexed PDF. The answer is based only on the passages "
    "retrieved from it, and the pages of those passages are listed next to it."
)


def make_handler(retriever: Any, llm: Any) -> Callable[[str], tuple[str, str]]:
    """Return the function behind the Ask button: question in, (answer, pages) out."""

    def respond(question: str) -> tuple[str, str]:
        if not question or not question.strip():
            return "Please enter a question.", ""
        result = answer(question, retriever, llm)
        return result.text, format_sources(result.pages)

    return respond


def build_demo(respond: Callable[[str], tuple[str, str]]) -> Any:
    """Lay out the interface: a question box and button, then the answer and its pages."""
    import gradio as gr

    with gr.Blocks(title=TITLE) as demo:
        gr.Markdown(DESCRIPTION)
        with gr.Row():
            question = gr.Textbox(
                label="Your question", placeholder="e.g. What is machine learning?", lines=2
            )
            ask = gr.Button("Ask")
        with gr.Row():
            answer_box = gr.Textbox(label="Answer", lines=5)
            sources_box = gr.Textbox(label="Sources (page numbers)", lines=3)
        ask.click(respond, inputs=question, outputs=[answer_box, sources_box])
    return demo


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Serve the Gradio question answering UI.")
    parser.add_argument("--config", default="configs/default.yaml", help="path to the YAML config")
    parser.add_argument(
        "--share",
        action="store_true",
        help="also create a temporary public gradio.live link (off by default)",
    )
    args = parser.parse_args(argv)

    load_env_file()
    try:
        config = load_config(args.config)
        retriever, llm = load_assistant(config)
    except (ConfigError, MissingAPIKeyError, FileNotFoundError) as exc:
        raise SystemExit(f"error: {exc}") from exc

    import gradio as gr

    # Gradio 6 takes the theme in launch() rather than in Blocks().
    build_demo(make_handler(retriever, llm)).launch(share=args.share, theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
