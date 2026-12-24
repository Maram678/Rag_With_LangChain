# PDF Question Answering with LangChain (RAG)

A retrieval-augmented question-answering assistant for a PDF you supply: it indexes the document once, retrieves the passages closest to a question, and asks a chat model to answer from those passages only. Each answer comes with the page numbers of the passages that were used, and the assistant is available as a Gradio page and as a terminal command.

## Problem

A chat model asked about a specific document answers from memory, which may be wrong or out of date, and gives no way to check the answer. Retrieval-augmented generation (RAG) narrows the task: find the relevant passages first, hand only those to the model, and tell the reader which pages they came from.

## Where it is useful

- Studying from a long textbook or set of lecture notes and wanting to go straight to the page that covers a topic.
- Looking things up in manuals, reports or policies where the answer must be traceable to a page.
- As a small, readable example of the load, split, embed, store, retrieve and prompt steps that larger RAG systems are built from.

It is a learning project. It has not been evaluated for answer quality (see Results and Limitations).

## Key features

- **Persistent index:** `ingest` embeds the PDF once into a Chroma collection on disk. Running it again replaces the old chunks instead of adding duplicates.
- **Grounded prompt:** the model is told to answer from the retrieved context and to say "I don't know" otherwise. If nothing is retrieved, the model is not called at all.
- **Page references:** one-based page numbers of the retrieved passages, without repeats, in retrieval order.
- **Three ways to use it:** a Gradio interface, a one-question terminal command, and the original notebook.
- **Retrieval evaluation:** a script that reports the hit rate at k on question and page pairs you write for your own document.
- **Injected components:** the embedding model, vector store and chat model are passed in, so the logic is tested offline with fakes.

## How it works

```mermaid
flowchart LR
    subgraph ingest["Ingest (once per document)"]
        A[PDF] --> B[PyPDFLoader<br/>one document per page]
        B --> C[Recursive character splitter<br/>1000 characters, no overlap]
        C --> D[FastEmbed<br/>thenlper/gte-large]
        D --> E[(Chroma<br/>on disk)]
    end
    subgraph ask["Ask (every question)"]
        Q[Question] --> R[MMR retriever<br/>k = 2]
        E --> R
        R --> P[System message with context<br/>plus the question]
        P --> M[Chat model<br/>through OpenRouter]
        M --> O[Answer and<br/>page numbers]
    end
```

| Setting | Default | Notes |
|---|---|---|
| Loader | `PyPDFLoader` | One document per page |
| Pages indexed (`max_pages`) | all | The original notebook used the first 50 |
| Chunk size / overlap | 1000 / 0 characters | `RecursiveCharacterTextSplitter` |
| Embedding model | `thenlper/gte-large` | Runs locally through FastEmbed |
| Vector store | Chroma, `index/chroma` | Collection `pdf_rag` |
| Retrieval | MMR, `k` = 2, `fetch_k` = 20 | `similarity` is also accepted |
| Chat model | `openai/gpt-oss-20b` | OpenRouter's OpenAI-compatible endpoint |
| Temperature | provider default | As in the notebook |

All of these live in [`configs/default.yaml`](configs/default.yaml).

The prompt is a system message followed by the question as the user message:

```
You are an AI Assistant that follows instructions extremely well. Please be truthful and give
direct answers. Please tell 'I don't know' if user query is not in CONTEXT.

CONTEXT: <the retrieved passages>
```

## Document

No document is included. **Supply your own PDF**, one that you have the right to use, and place it at `data/document.pdf` (or pass `--pdf path/to/file.pdf`). The `data/` and `index/` folders are ignored by git.

```
data/
└── document.pdf      # your PDF, with a text layer (scanned pages need OCR first)
index/
└── chroma/           # created by the ingest command
```

The original Colab run used a PDF of the textbook *Machine Learning* by Tom M. Mitchell (421 pages according to the PDF metadata in the stored output). That book is under copyright. It is not included or linked here, and nothing in this repository depends on it.

Two things leave your machine when you ask a question: the question and the retrieved passages, which are sent to OpenRouter and the model provider behind it. Embedding and retrieval run locally.

## Results

No retrieval or answer-quality metrics were recorded in the original notebook, so there are no scores to report.

What the stored outputs of the original Colab run do show:

- The first 50 pages of the textbook were split into 131 chunks.
- One question, "what is machine learing ?" (spelling as typed), returned a one-paragraph definition of machine learning. The notebook printed `Page14` and `Page1` as sources. Those are zero-based indices, so the passages came from pages 15 and 2 of the PDF. This is a single unscored example, not an evaluation.

The refactored code in this repository has not been run against a real PDF, embedding model or chat model (see "What the tests cover"). To measure retrieval on your own document, write a questions file and run:

```bash
python -m pdf_rag.evaluate --questions eval/questions.json --k 2 --output outputs/retrieval.json
```

The file is a JSON list. `expected_page` is the one-based page of the PDF that contains the answer:

```json
[
  {"question": "A question whose answer is on one page of your PDF", "expected_page": 12},
  {"question": "Another question, about a different page", "expected_page": 87}
]
```

A question counts as a hit when its expected page is among the pages of the `k` retrieved chunks, and the script prints hits divided by questions. Only retrieval is measured, so this needs no API key.

## Getting started

Requires Python 3.10 or later and an [OpenRouter](https://openrouter.ai) API key for answering questions. Indexing and retrieval evaluation need no key.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

cp .env.example .env             # Windows: copy .env.example .env
# then open .env and paste your key after OPENROUTER_API_KEY=
```

The key is read from the `OPENROUTER_API_KEY` environment variable, or from a `.env` file in the folder you run the commands from. A real environment variable takes priority over the file.

```bash
# Index your PDF (the first run downloads the embedding model, a large one-time download)
python -m pdf_rag.ingest --config configs/default.yaml
python -m pdf_rag.ingest --pdf path/to/file.pdf        # same, with another PDF

# Ask one question in the terminal
python -m pdf_rag.cli "Your question about the document"

# Start the Gradio interface on this machine; add --share for a temporary public link
python -m pdf_rag.app

# Retrieval hit rate on your own question and page pairs
python -m pdf_rag.evaluate --questions eval/questions.json

# Tests and lint
pytest
ruff check .
```

Run `ingest` again after changing the PDF, `max_pages`, the chunk settings or the embedding model. The retrieval and chat model settings can be changed without re-indexing.

### What the tests cover

The tests run offline with no API key, PDF or model download. They use fake retrievers, stores and chat models, plus LangChain's own in-memory vector store with deterministic fake embeddings.

| Covered by tests | Not yet run with real components |
|---|---|
| Chunking, `max_pages`, one-based page metadata | Reading a real PDF with `PyPDFLoader` |
| Replacing old chunks on a second ingest (fake and in-memory stores) | Embedding with FastEmbed `thenlper/gte-large` |
| Prompt structure: system and user message containing context and question | Writing to and reading from a real Chroma collection |
| Sources de-duplicated, ordered, one-based | Calling a chat model through OpenRouter |
| `answer()` with a fake retriever and model, including the "I don't know" path | Launching the Gradio interface |
| Hit-rate computation and questions file validation | Running the notebook end to end |
| Config loading and validation, `.env` parsing, missing API key error | |
| Notebook is valid, has no outputs, and its code cells parse | |

The code that touches Chroma, FastEmbed, `langchain-openai`, `langchain-community` and Gradio was written against the current interfaces of those libraries (`langchain-chroma` 1.2, `langchain-community` 0.4, `langchain-openai` 1.8, Gradio 6) but those packages were not installed in the test environment. Treat the first real run as the first integration test.

## Project structure

```
Rag_With_LangChain/
├── README.md
├── pyproject.toml              # dependencies, pytest and ruff settings
├── .env.example                # OPENROUTER_API_KEY placeholder
├── configs/default.yaml        # every path and setting
├── src/pdf_rag/
│   ├── config.py               # Config dataclass, YAML and .env loading, API key lookup
│   ├── components.py           # real embedding model, Chroma store and chat model (lazy imports)
│   ├── ingest.py               # load, split, embed, persist
│   ├── rag.py                  # prompt, retriever, answer, page sources
│   ├── cli.py                  # one question in the terminal
│   ├── app.py                  # Gradio interface
│   └── evaluate.py             # retrieval hit rate at k
├── tests/                      # offline tests with fakes
└── notebooks/Rag_with_Langchain.ipynb   # cleaned copy of the original Colab notebook
```

## Changes from the original notebook

The pipeline, chunk settings, embedding model, MMR retrieval with `k` = 2 and the prompt's instructions are the author's. These things were changed, each for the reason given:

- **Dependencies.** `requirements.txt` listed `openai` and `faiss-cpu`, which the code never used, and left out `langchain-community`, `pypdf`, `fastembed`, `chromadb`, `gradio` and the OpenAI client wrapper. `pyproject.toml` now lists what is imported.
- **Deprecated imports.** `langchain.chat_models.ChatOpenAI`, `langchain.vectorstores.Chroma` and `langchain.text_splitter` were replaced by `langchain-openai`, `langchain-chroma` and `langchain-text-splitters`. The stored output already carried a deprecation warning for `ChatOpenAI`. An unused `HuggingFaceHub` import was removed.
- **API key.** The OpenRouter key was typed into `OPENAI_API_KEY`. It is now read from `OPENROUTER_API_KEY` (environment or `.env`) and passed to the client explicitly, so it cannot be confused with a real OpenAI key. A missing key produces a clear error before anything is loaded.
- **Prompt format.** The template wrapped its text in Mistral-style `<s>[INST] ... [/INST]` tags, but it was sent through a chat API to a model that does not use them, so the tags reached the model as literal text. The same instructions are now a system message, with the question as the user message.
- **Pages indexed.** Only `pages[:50]` were indexed, with no explanation, so questions about later chapters could not be answered. `max_pages` is now a setting and defaults to the whole document. Set `max_pages: 50` to reproduce the original.
- **Page numbers.** `PyPDFLoader` counts pages from zero and the notebook printed that index. Sources are now one-based, matching what a PDF viewer shows, and repeated pages are listed once.
- **Index lifecycle.** The notebook embedded the document in every session with `Chroma.from_documents`; running that cell twice stored every chunk twice. Indexing is now a separate `ingest` command that empties the collection before writing, and the app and CLI only read the index.
- **Chat model id.** The notebook used `openai/gpt-oss-20b:free`. That free variant was not in OpenRouter's public model list on 24 December 2026, while `openai/gpt-oss-20b` was, so the default is the same model without the `:free` suffix. This route is billed per token; check OpenRouter for current prices, or set `llm_model` to any chat model listed there, including a free one.
- **Empty retrieval.** If the retriever returns nothing, the answer is "I don't know." and the model is not called, instead of sending a prompt with an empty context.
- **Gradio.** `share=True` created a public link by default; it is now off unless `--share` is given. The expired `gradio.live` link from the stored output is not reproduced. The interface title no longer names a specific book, and emoji were removed from labels. The Soft theme is kept and is passed to `launch()`, where Gradio 6 expects it.
- **Added around the pipeline.** A config file, a terminal command, a retrieval evaluation script and tests. No new model or service was added.

## Limitations

- **Not evaluated.** There are no retrieval or answer-quality numbers, and the refactored pipeline has not been run with real models.
- **Small context.** Two chunks of up to 1000 characters with no overlap is very little context. An answer that spans a chunk boundary or several sections can be missed.
- **Sources are not verified citations.** The pages listed are those of the retrieved chunks. They are shown even if the model did not use them or replied "I don't know".
- **The instruction is the only guard.** The model is asked to answer from the context only; nothing checks that it did.
- **Page positions, not printed page numbers.** Page 15 means the fifteenth page of the PDF file, which may differ from the number printed on the page.
- **Text PDFs only.** Scanned pages need OCR first, and equations, tables and figures are extracted poorly or not at all.
- **One document per index.** Ingesting a new PDF replaces the previous one.
- **Embeddings depend on the FastEmbed version.** The original run logged a FastEmbed warning that `thenlper/gte-large` now uses mean pooling instead of CLS embedding, so retrieval may differ between versions. Re-run `ingest` after upgrading FastEmbed.
- **Model availability.** Model ids and free tiers on OpenRouter change over time, and free tiers are rate limited.

## Next steps

- Write an evaluation set for a document and record the hit rate at several values of `k`
- Compare chunk overlap, MMR against plain similarity search, and a larger `k`
- Show the retrieved passages in the interface next to the answer
- Score answers for faithfulness to the retrieved context
- Support several documents in one index, with the file name in the sources

## Source

Refactored from my Google Colab notebook. A cleaned copy without outputs is kept in [`notebooks/Rag_with_Langchain.ipynb`](notebooks/Rag_with_Langchain.ipynb); it follows the same steps in the same order and calls the code in `src/`.

The pipeline follows the standard LangChain retrieval-augmented generation pattern found in LangChain's documentation and many public tutorials: load, split, embed, store, retrieve, prompt. It is not a novel design.

## Licence

Released under the [MIT License](LICENSE).
