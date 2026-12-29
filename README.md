# RAG Document Assistant

A document-based **Retrieval-Augmented Generation (RAG)** project built using Python, LangChain, Sentence Transformers, FAISS and Groq LLM.

This project explores how Large Language Models (LLMs) can answer questions using information retrieved from external documents.

## Project Overview

This repository contains two implementations:

### 1. Basic RAG
An initial implementation of the RAG pipeline using Jupyter notebooks.

- Document loading
- Text splitting and chunking
- Embedding generation
- Vector-based retrieval
- LLM-based response generation

### 2. Modular RAG
An organized implementation with reusable Python modules.

- Document loading
- Embedding management
- FAISS vector storage
- Query-based document retrieval
- Groq LLM integration
- Context-based answer generation

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangChain | RAG pipeline components |
| Sentence Transformers | Text embeddings |
| FAISS | Vector similarity search |
| Groq | LLM inference |
| Jupyter Notebook | Experimentation and development |

## Project Structure

```text
RAG-Document-Assistant/
│
├── basic-rag/
│   ├── document.ipynb
│   └── pdf_loader.ipynb
│
├── data/
│   └── text_files/
│
├── src/
│   └── ytrag/
│       ├── __init__.py
│       ├── data_loader.py
│       ├── embedding.py
│       ├── search.py
│       └── vectorstore.py
│
├── app.py
├── requirements.txt
├── pyproject.toml
├── uv.lock
├── test_groq.py
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Pritam081-ctrl/RAG-Document-Assistant.git

cd RAG-Document-Assistant
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Groq API key

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Get your API key from [Groq Console](https://console.groq.com/).

**Never upload your `.env` file or expose your API key on GitHub.**

### 5. Run the application

```bash
python app.py
```

## Learning Objectives

- Understand the fundamentals of Retrieval-Augmented Generation.
- Explore document ingestion and text chunking.
- Generate semantic embeddings.
- Perform similarity-based document retrieval.
- Integrate an LLM with retrieved context.
- Organize a RAG application using modular Python code.

## Future Improvements

- Support additional document formats.
- Improve retrieval accuracy.
- Add a user-friendly interface.
- Implement advanced retrieval strategies.
- Explore conversational RAG.

## Author

**Pritam Mohanty**

GitHub: [Pritam081-ctrl](https://github.com/Pritam081-ctrl)