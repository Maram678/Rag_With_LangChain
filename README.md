📘 Machine Learning PDF Assistant
🤖 Overview

Machine Learning PDF Assistant is an intelligent RAG (Retrieval-Augmented Generation) system that allows you to ask questions about  “Machine Learning” textbook, and get accurate answers directly from the book content — along with page references!

It combines LangChain, OpenRouter, and Gradio to create an interactive chatbot that can search, reason, and answer in a human-like way.

🧠 Key Features

📄 PDF Parsing: Reads and processes the book using PyPDFLoader.

✂️ Smart Text Chunking: Splits text into semantically meaningful parts for efficient retrieval.

💾 Vector Database: Stores embeddings using ChromaDB and FastEmbed.

🔍 RAG Pipeline: Retrieves the most relevant text chunks and sends them to an LLM for context-based answers.

💬 Interactive Chat UI: Built with Gradio, featuring a clean and smart interface.

📚 Source Tracking: Displays page numbers where the answer was found in the book.

⚙️ Tech Stack

LangChain — for chaining the RAG components

OpenRouter API — to access large language models

Gradio — for the user interface

ChromaDB — for vector storage and retrieval

PyPDFLoader — for loading and reading PDF content

🚀 How It Works

The system loads and splits the PDF into chunks.

Each chunk is converted into a numerical vector using FastEmbed.

When a user asks a question, the retriever finds the most relevant chunks.

These chunks are sent to the OpenRouter LLM via LangChain.

The AI responds with an answer and cites the pages it used.

💡 Example Query

User: What is Machine Learning?

AI: Machine learning is the study of computer algorithms that improve automatically through experience.

📚 Reference: Page 1, Page 2