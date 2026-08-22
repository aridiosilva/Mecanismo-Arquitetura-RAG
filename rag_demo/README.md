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
