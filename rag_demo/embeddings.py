"""
embeddings.py — Função de embedding local baseada em TF-IDF.

Este protótipo usa TF-IDF (via scikit-learn) em vez de um modelo de
embedding neural (como sentence-transformers, OpenAI ou Voyage AI) para
que o exemplo rode 100% offline, sem downloads de modelo nem chamadas
de API externas.

EM PRODUÇÃO, troque esta classe por uma chamada a um modelo de embedding
de verdade (ex: Voyage AI `voyage-3`, OpenAI `text-embedding-3-small`,
ou um modelo local como `sentence-transformers/all-MiniLM-L6-v2`) — eles
capturam similaridade semântica, enquanto TF-IDF captura apenas
sobreposição de palavras/termos. A interface (fit/embed) foi desenhada
para tornar essa troca simples.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from chromadb import EmbeddingFunction


class TfidfEmbeddingFunction(EmbeddingFunction):
    """Embedding function compatível com a interface esperada pelo ChromaDB
    (um objeto chamável que recebe lista de textos e devolve lista de vetores).
    """

    def __init__(self, vectorizer: TfidfVectorizer = None):
        self.vectorizer = vectorizer or TfidfVectorizer(
            max_features=4096,
            ngram_range=(1, 2),
            strip_accents="unicode",
            lowercase=True,
        )

    def fit(self, corpus):
        """Treina o vetorizador sobre o corpus completo de chunks."""
        self.vectorizer.fit(corpus)

    def __call__(self, input):
        # ChromaDB chama a embedding function passando `input` (lista de strings)
        vectors = self.vectorizer.transform(input)
        vectors = normalize(vectors)  # normaliza para usar similaridade de cosseno
        return vectors.toarray().tolist()

    def name(self):
        return "tfidf-local"

    @staticmethod
    def build_from_config(config):
        return TfidfEmbeddingFunction()

    def get_config(self):
        return {}
