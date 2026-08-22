"""
ingest.py — Fase de INDEXAÇÃO do pipeline RAG.

Lê os documentos da pasta docs/, divide em chunks, gera embeddings
com um modelo local (sentence-transformers) e grava tudo em uma
coleção persistente do ChromaDB.

Uso:
    python ingest.py
"""

import os
import glob
import hashlib
import pickle

import chromadb
from embeddings import TfidfEmbeddingFunction

DOCS_DIR = "docs"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "empresa_politicas"
VECTORIZER_PATH = os.path.join(CHROMA_DIR, "vectorizer.pkl")

# Parâmetros de chunking
CHUNK_SIZE = 500       # caracteres por chunk (aprox.)
CHUNK_OVERLAP = 100     # sobreposição entre chunks consecutivos


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """Divide um texto em pedaços (chunks) com sobreposição.

    Estratégia simples baseada em parágrafos: tenta respeitar quebras de
    parágrafo (\n\n) e só corta no meio de uma frase quando o parágrafo
    é maior que chunk_size.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    chunks = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) + 1 <= chunk_size:
            current = (current + "\n\n" + para).strip()
        else:
            if current:
                chunks.append(current)
            # se o próprio parágrafo já é maior que o chunk, quebra por tamanho
            if len(para) > chunk_size:
                start = 0
                while start < len(para):
                    end = start + chunk_size
                    chunks.append(para[start:end])
                    start = end - overlap
                current = ""
            else:
                current = para

    if current:
        chunks.append(current)

    # aplica overlap entre chunks consecutivos (junta o final do anterior)
    overlapped = []
    for i, c in enumerate(chunks):
        if i == 0:
            overlapped.append(c)
        else:
            prev_tail = chunks[i - 1][-overlap:]
            overlapped.append((prev_tail + "\n\n" + c).strip())

    return overlapped


def load_documents(docs_dir: str):
    """Carrega todos os .txt da pasta docs/ e retorna lista de (nome, texto)."""
    files = sorted(glob.glob(os.path.join(docs_dir, "*.txt")))
    documents = []
    for path in files:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        documents.append((os.path.basename(path), text))
    return documents


def build_index():
    print(f"Lendo documentos de '{DOCS_DIR}/'...")
    documents = load_documents(DOCS_DIR)
    if not documents:
        print("Nenhum documento .txt encontrado. Adicione arquivos em docs/ e rode novamente.")
        return

    os.makedirs(CHROMA_DIR, exist_ok=True)

    # Gera os chunks primeiro, pois o vetorizador TF-IDF precisa ser
    # "treinado" (fit) sobre o corpus completo antes de gerar embeddings.
    all_chunks, all_ids, all_metadatas = [], [], []
    for filename, text in documents:
        chunks = chunk_text(text)
        print(f"  {filename}: {len(chunks)} chunk(s)")
        for i, chunk in enumerate(chunks):
            chunk_id = hashlib.md5(f"{filename}-{i}".encode()).hexdigest()
            all_chunks.append(chunk)
            all_ids.append(chunk_id)
            all_metadatas.append({"source": filename, "chunk_index": i})

    print("Treinando vetorizador de embeddings (TF-IDF local, sem downloads)...")
    embedding_fn = TfidfEmbeddingFunction()
    embedding_fn.fit(all_chunks)

    # Salva o vetorizador treinado para reutilizar exatamente o mesmo
    # espaço vetorial na hora da consulta (query.py).
    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(embedding_fn.vectorizer, f)

    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Recria a coleção do zero a cada execução (simples para o protótipo)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(documents=all_chunks, ids=all_ids, metadatas=all_metadatas)

    print(f"\nIndexação concluída: {len(all_chunks)} chunks armazenados em '{CHROMA_DIR}/'.")


if __name__ == "__main__":
    build_index()
