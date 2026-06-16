import os
from typing import List, Dict, Tuple

import chromadb
import tiktoken
from openai import OpenAI
from pypdf import PdfReader


# =========================
# CONFIG
# =========================

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
EMBED_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o-mini"

enc = tiktoken.get_encoding("cl100k_base")

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="pdf_rag")


# =========================
# PDF LOADER
# =========================

def load_pdf(file_path: str) -> str:
    reader = PdfReader(file_path)
    text = []

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text.append(page_text)

    return "\n".join(text)


# =========================
# CHUNKING
# =========================

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> List[Dict]:

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    tokens = enc.encode(text)
    stride = chunk_size - overlap

    chunks = []

    for start in range(0, len(tokens), stride):
        end = min(start + chunk_size, len(tokens))

        chunk_tokens = tokens[start:end]
        chunk_str = enc.decode(chunk_tokens)

        chunks.append({
            "text": chunk_str,
            "start": start,
            "end": end
        })

        if end == len(tokens):
            break

    return chunks


# =========================
# EMBEDDINGS
# =========================

def embed_texts(texts: List[str]) -> List[List[float]]:
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=texts
    )
    return [item.embedding for item in response.data]


# =========================
# STORE IN CHROMA
# =========================

def store_chunks(file_id: str, chunks: List[Dict]):

    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)

    ids = [f"{file_id}_{i}" for i in range(len(chunks))]

    metadatas = [
        {
            "file_id": file_id,
            "chunk_id": i,
            "start": c["start"],
            "end": c["end"]
        }
        for i, c in enumerate(chunks)
    ]

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )


# =========================
# RETRIEVAL
# =========================

def retrieve(query: str, k: int = 6):

    query_emb = embed_texts([query])[0]

    results = collection.query(
        query_embeddings=[query_emb],
        n_results=k
    )

    docs = results["documents"][0]
    distances = results["distances"][0]
    metas = results["metadatas"][0]

    return list(zip(docs, distances, metas))


# =========================
# RERANKING
# =========================

def rerank(query: str, results: List[Tuple]):

    q_tokens = set(query.lower().split())

    scored = []

    for doc, dist, meta in results:

        d_tokens = set(doc.lower().split())

        lexical_overlap = len(q_tokens & d_tokens)
        similarity = 1 / (1 + dist)

        score = (0.3 * lexical_overlap) + (0.7 * similarity)

        scored.append((doc, score, meta))

    scored.sort(key=lambda x: x[1], reverse=True)

    return scored


# =========================
# LLM ANSWER
# =========================

def generate_answer(query: str, context: str) -> str:

    prompt = f"""
You are a precise assistant.
Use ONLY the context below.

Context:
{context}

Question:
{query}

If the context does not contain the answer, say you don't know.
"""

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content


# =========================
# PIPELINE
# =========================

def ask(query: str, k: int = 6):

    retrieved = retrieve(query, k=k)
    ranked = rerank(query, retrieved)

    top_context = "\n\n".join([doc for doc, _, _ in ranked[:3]])

    return generate_answer(query, top_context)


# =========================
# ADD PDF
# =========================

def add_pdf(file_path: str, file_id: str):

    text = load_pdf(file_path)
    chunks = chunk_text(text)
    store_chunks(file_id, chunks)

