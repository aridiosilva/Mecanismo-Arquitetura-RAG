"""
query.py — Fase de CONSULTA (retrieval + geração) do pipeline RAG.

Recebe uma pergunta do usuário, busca os chunks mais relevantes no
ChromaDB e usa o Claude (Anthropic API) para gerar uma resposta
baseada apenas nesse contexto recuperado.

Uso:
    export ANTHROPIC_API_KEY="sua-chave-aqui"
    python query.py "Quantos dias de férias eu tenho direito?"

    # ou modo interativo:
    python query.py
"""

import os
import sys
import pickle

import chromadb
from embeddings import TfidfEmbeddingFunction
import anthropic

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "empresa_politicas"
VECTORIZER_PATH = os.path.join(CHROMA_DIR, "vectorizer.pkl")
TOP_K = 3  # número de chunks recuperados por pergunta
MODEL = "claude-sonnet-4-5"

SYSTEM_PROMPT = """Você é um assistente de RH que responde perguntas de colaboradores
com base EXCLUSIVAMENTE no contexto fornecido abaixo, extraído das políticas internas
da empresa.

Regras:
- Responda apenas com base no contexto fornecido. Não invente informações.
- Se a resposta não estiver no contexto, diga claramente que não encontrou
  essa informação nas políticas disponíveis.
- Sempre que possível, cite o documento-fonte (campo "source" nos metadados)
  usado para embasar a resposta.
- Seja direto e objetivo.
"""


def get_collection():
    # Reutiliza o MESMO vetorizador TF-IDF treinado em ingest.py, para
    # que perguntas e chunks caiam no mesmo espaço vetorial.
    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)
    embedding_fn = TfidfEmbeddingFunction(vectorizer=vectorizer)

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_collection(name=COLLECTION_NAME, embedding_function=embedding_fn)


def retrieve(collection, question: str, top_k: int = TOP_K):
    """Busca os top_k chunks mais similares à pergunta no ChromaDB."""
    results = collection.query(query_texts=[question], n_results=top_k)
    chunks = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]
    return list(zip(chunks, metadatas, distances))


def build_prompt(question: str, retrieved):
    context_blocks = []
    for i, (chunk, meta, dist) in enumerate(retrieved, start=1):
        context_blocks.append(
            f"[Trecho {i} | Fonte: {meta['source']}]\n{chunk}"
        )
    context = "\n\n---\n\n".join(context_blocks)

    user_message = f"""Contexto recuperado das políticas internas:

{context}

---

Pergunta do colaborador: {question}"""
    return user_message


def answer_question(client: anthropic.Anthropic, collection, question: str, verbose: bool = True):
    retrieved = retrieve(collection, question)

    if verbose:
        print("\n--- Chunks recuperados ---")
        for chunk, meta, dist in retrieved:
            print(f"  [{meta['source']}] (distância={dist:.3f}) {chunk[:80]}...")
        print("--------------------------\n")

    user_message = build_prompt(question, retrieved)

    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    return response.content[0].text


def main():
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERRO: defina a variável de ambiente ANTHROPIC_API_KEY antes de rodar.")
        print('Exemplo: export ANTHROPIC_API_KEY="sk-ant-..."')
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)
    collection = get_collection()

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        answer = answer_question(client, collection, question)
        print(answer)
    else:
        print("Modo interativo. Digite 'sair' para encerrar.\n")
        while True:
            question = input("Pergunta: ").strip()
            if question.lower() in ("sair", "exit", "quit"):
                break
            if not question:
                continue
            answer = answer_question(client, collection, question)
            print(f"\nResposta: {answer}\n")


if __name__ == "__main__":
    main()
