# RAG (Retrieval-Augmented Generation)

Um mecanismo RAG (Retrieval-Augmented Generation) personalizado combina busca de informação com geração de texto por LLM. Vou explicar a arquitetura e o passo a passo prático para construir um.

## Entendendo a Necessidade do Mecanismo RAG

### O conceito

RAG (Retrieval-Augmented Generation, ou "geração aumentada por recuperação") é uma técnica que combina dois componentes: um sistema de busca de informação (retrieval) e um modelo de linguagem generativo (LLM, como o Claude). Em vez de o modelo responder apenas com o que aprendeu durante o treinamento, o RAG busca primeiro trechos relevantes de uma base de conhecimento externa e depois entrega esses trechos ao modelo como contexto, junto com a pergunta do usuário, para que ele gere a resposta com base neles.

É basicamente dar ao modelo um "livro aberto" na hora de responder, em vez de deixá-lo confiar só na memória.

### Por que existe essa necessidade prática

Um LLM como o Claude tem duas limitações estruturais importantes. A primeira é o corte de conhecimento: o modelo só "sabe" o que existia até a data em que foi treinado, então não tem acesso nativo a informações novas, a eventos recentes, nem a dados privados de uma empresa ou pessoa (documentos internos, bancos de dados, e-mails, políticas de RH, catálogos de produtos, etc.). A segunda é a alucinação: quando o modelo não tem certeza ou não possui a informação, ele pode gerar uma resposta que soa plausível mas é factualmente incorreta, porque sua natureza é prever a continuação mais provável de um texto, não consultar uma fonte de verdade.

Existem outras formas de contornar isso, mas cada uma tem um limite prático. Colocar tudo no prompt funciona para poucos documentos, mas não escala: uma janela de contexto grande custa caro e fica lenta, além de ter um teto de tamanho. Fazer fine-tuning (retreinar o modelo com dados novos) resolve parte do problema, mas é caro, demorado, precisa ser refeito toda vez que os dados mudam, e mesmo assim não garante que o modelo vai "citar" a informação corretamente. O RAG surge como um meio-termo prático: mantém uma base de dados externa e atualizável, e só busca o que é relevante para cada pergunta, sem precisar reprocessar ou re-treinar nada quando os dados mudam.

### Os benefícios principais

O RAG resolve o problema de atualização de conhecimento sem re-treinar o modelo: basta atualizar os documentos na base de dados vetorial e a próxima consulta já reflete essa mudança, geralmente em minutos ao invés de dias ou semanas.

Ele permite personalização com dados privados: uma empresa pode fazer o modelo responder com base em seus próprios manuais, contratos, tickets de suporte, código-fonte, etc., sem enviar esses dados para re-treinamento em um modelo de terceiros, e sem precisar de um modelo genérico "adivinhar" políticas internas que ele nunca viu.

Reduz alucinações de forma mensurável, porque a resposta fica ancorada em documentos reais, e o modelo pode ser instruído a admitir quando a informação não está disponível na base, em vez de inventar algo plausível.

Oferece rastreabilidade e verificabilidade: como o RAG recupera trechos específicos, é possível mostrar ao usuário exatamente qual documento ou fonte embasou a resposta (como fiz no protótipo que te entreguei, citando o arquivo de origem), o que é essencial em contextos como jurídico, financeiro, médico ou compliance, onde "confie em mim" não é suficiente.

É mais barato e mais rápido de manter do que fine-tuning: não exige GPUs para retreinar, não precisa de um cientista de dados a cada atualização, e o custo por consulta é previsível (embedding + busca vetorial + uma chamada ao LLM).

Escala melhor com o tamanho da base de conhecimento: enquanto colocar tudo no prompt tem um teto rígido (a janela de contexto do modelo), o RAG pode indexar milhões de documentos, porque a busca vetorial filtra e recupera só os poucos trechos relevantes antes de enviar ao modelo.

### Em resumo

O RAG existe porque separar "o que o modelo sabe fazer" (raciocinar, escrever, sintetizar) de "o que o modelo sabe sobre o mundo" (fatos, dados privados, informações atualizadas) é mais barato, mais flexível e mais confiável do que tentar colocar tudo dentro dos pesos do modelo. Ele transforma o LLM de "alguém que decora tudo" em "alguém que sabe pesquisar rápido antes de responder" — e é exatamente esse padrão que implementamos no protótipo Python + ChromaDB + Claude que te entreguei antes.

# Visão geral da arquitetura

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
