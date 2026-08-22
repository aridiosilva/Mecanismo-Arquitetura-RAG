# RAG (Retrieval-Augmented Generation)

Um mecanismo RAG (Retrieval-Augmented Generation) personalizado combina busca de informação com geração de texto por LLM. Vou explicar a arquitetura e o passo a passo prático para construir um.

## Visão geral da arquitetura

O RAG tem duas fases principais: indexação (offline, feita uma vez ou periodicamente) e consulta (online, a cada pergunta do usuário).

Na indexação, você pega seus documentos (PDFs, páginas web, banco de dados, etc.), quebra em pedaços menores (chunks), transforma cada pedaço em um vetor numérico (embedding) e guarda tudo em um banco de dados vetorial. Na consulta, você transforma a pergunta do usuário em embedding também, busca os chunks mais parecidos no banco vetorial, e injeta esses chunks como contexto no prompt que vai para o LLM, que então gera a resposta final.

## Passo a passo para construir

**1. Coleta e preparação dos dados**
Reúna os documentos-fonte (docs internos, artigos, manuais, etc.) e limpe o texto, removendo ruído como cabeçalhos repetidos, HTML desnecessário, etc.

**2. Chunking (divisão em pedaços)**
Divida os textos em blocos de tamanho razoável, geralmente entre 200 e 800 tokens, com alguma sobreposição (overlap) entre pedaços consecutivos para não perder contexto nas bordas. Ferramentas como o `RecursiveCharacterTextSplitter` do LangChain ou splitters baseados em estrutura semântica (por parágrafo, seção, markdown) costumam funcionar bem.

**3. Geração de embeddings**
Cada chunk é convertido em um vetor usando um modelo de embedding, como `text-embedding-3-small` da OpenAI, modelos da Voyage AI, ou opções open-source como `sentence-transformers` (ex: `all-MiniLM-L6-v2`, `BAAI/bge-m3`).

**4. Armazenamento em banco vetorial**
Guarde os vetores junto com metadados (fonte, título, data, etc.) em um banco vetorial. Opções populares incluem Chroma e FAISS (bons para começar localmente), Pinecone, Weaviate, Qdrant e pgvector (extensão do Postgres, ótima se você já usa esse banco).

**5. Recuperação (retrieval)**
Na hora da consulta, gere o embedding da pergunta e busque os k chunks mais similares (geralmente por similaridade de cosseno). Vale considerar técnicas adicionais como busca híbrida (combinando busca vetorial com busca por palavra-chave BM25) e reranking (usar um modelo específico, como um cross-encoder, para reordenar os resultados por relevância antes de enviar ao LLM).

**6. Geração da resposta**
Monte um prompt que inclua a pergunta do usuário e os chunks recuperados como contexto, instruindo o modelo a responder com base apenas nesse contexto e citar as fontes quando possível. Envie esse prompt a um LLM (Claude, GPT, modelo local, etc.).

## Stack simples para prototipar

Para uma primeira versão funcional, uma combinação comum é: Python, LangChain ou LlamaIndex como framework de orquestração, Chroma como banco vetorial local, um modelo de embedding open-source ou da OpenAI, e a API do Claude para geração.

## Pontos de atenção

A qualidade do chunking costuma impactar mais os resultados do que a escolha do modelo de embedding. Vale também pensar em atualização incremental do índice (não reprocessar tudo a cada mudança), avaliação sistemática (ter um conjunto de perguntas e respostas esperadas para medir se as respostas recuperadas fazem sentido), e cuidado com o tamanho da janela de contexto do LLM ao decidir quantos chunks incluir.

Se quiser, posso te ajudar a montar um protótipo de código funcional (por exemplo em Python com Chroma + Claude), ou aprofundar em alguma etapa específica, como escolha de estratégia de chunking, reranking, ou avaliação de qualidade. É só me dizer qual caminho prefere seguir.

# Protótipo de RAG Personalizado (Python + ChromaDB + Claude)

Pipeline mínimo e funcional de Retrieval-Augmented Generation, usando
políticas internas de RH fictícias como base de conhecimento de exemplo.

## Estrutura

```
rag_demo/
├── docs/                       # documentos-fonte (.txt)
│   ├── politica_ferias.txt
│   ├── politica_home_office.txt
│   └── politica_reembolso.txt
├── embeddings.py               # função de embedding (TF-IDF local)
├── ingest.py                   # fase 1: indexação (chunking + embeddings -> ChromaDB)
├── query.py                    # fase 2: consulta (retrieval + geração com Claude)
├── requirements.txt
└── README.md
```

## Como funciona

1. **`ingest.py`** lê os `.txt` da pasta `docs/`, divide cada um em chunks
   (~500 caracteres, com overlap de 100), gera embeddings e salva tudo em
   uma coleção persistente do ChromaDB (`chroma_db/`).
2. **`query.py`** recebe a pergunta do usuário, gera o embedding da
   pergunta, busca os 3 chunks mais similares no ChromaDB e monta um
   prompt contendo esses trechos como contexto. Esse prompt é enviado ao
   Claude (`claude-sonnet-4-5`), que responde com base apenas no contexto
   recuperado — e é instruído a citar a fonte e a admitir quando não sabe.

## Sobre o embedding usado neste protótipo

Para que o exemplo rode **sem downloads de modelo nem chaves de API
extras**, os embeddings são gerados com TF-IDF (`scikit-learn`), não com
um modelo neural. Isso é suficiente para demonstrar o pipeline, mas TF-IDF
captura apenas sobreposição de palavras, não similaridade semântica real
(ex.: não sabe que "moradia remota" e "home office" são parecidos).

**Para uso real, troque a classe `TfidfEmbeddingFunction` em
`embeddings.py`** por uma chamada a um modelo de embedding de verdade,
por exemplo:

- `sentence-transformers` local (ex: `all-MiniLM-L6-v2` ou `BAAI/bge-m3`)
- Voyage AI (`voyage-3`) — recomendado oficialmente para uso com Claude
- OpenAI (`text-embedding-3-small`)

A interface (`fit` + `__call__`) foi desenhada para tornar essa troca simples.

## Como rodar

```bash
pip install -r requirements.txt

# 1. Indexar os documentos
python ingest.py

# 2. Fazer perguntas (requer chave da API Anthropic)
export ANTHROPIC_API_KEY="sua-chave-aqui"
python query.py "Quantos dias de férias eu tenho direito?"

# ou modo interativo:
python query.py
```

## Exemplo de saída esperada

```
--- Chunks recuperados ---
  [politica_ferias.txt] (distância=0.728) Política de Férias da Empresa...
  [politica_ferias.txt] (distância=0.775) ...não pode ser inferior a 14 dias...
  [politica_ferias.txt] (distância=0.878) ...aquisitivos consecutivos...
--------------------------

Resposta: De acordo com a Política de Férias (politica_ferias.txt), você
tem direito a 30 dias corridos de férias por ano, após completar 12 meses
de trabalho (período aquisitivo)...
```

## Próximos passos para evoluir o protótipo

- Trocar TF-IDF por embeddings semânticos reais (ver seção acima).
- Adicionar suporte a PDF/DOCX/HTML em `ingest.py` (não só `.txt`).
- Busca híbrida: combinar similaridade vetorial com busca por palavra-chave (BM25).
- Reranking dos chunks recuperados com um cross-encoder antes de montar o prompt.
- Avaliação: montar um conjunto de perguntas/respostas esperadas e medir
  taxa de acerto do retrieval e qualidade das respostas geradas.
- Expor via API (FastAPI) ou interface web simples para uso por outras pessoas.
