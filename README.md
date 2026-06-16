# PDF RAG System (OpenAI + ChromaDB)

A simple Retrieval-Augmented Generation (RAG) system that allows you to:

- Upload PDFs
- Chunk and embed text
- Store embeddings in ChromaDB
- Query documents using natural language
- Generate grounded answers using GPT-4o-mini

---

## Tech Stack

- Python
- OpenAI Embeddings (text-embedding-3-small)
- GPT-4o-mini
- ChromaDB (vector database)
- PyPDF (PDF parsing)
- Tiktoken (token-based chunking)

---

## How it works

### Ingestion
PDF → Text → Chunk → Embed → Store in ChromaDB

### Query
Question → Embed → Retrieve → Rerank → LLM → Answer

---

## Run Locally

```bash
pip install -r requirements.txt