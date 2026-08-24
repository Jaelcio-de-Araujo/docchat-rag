import faiss
import numpy as np


class VectorStore:
    """Banco vetorial em memória utilizando FAISS com busca por produto interno / cosseno."""

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.texts: list[str] = []

    def add_texts(self, texts: list[str], embeddings: np.ndarray) -> None:
        """Adiciona textos e seus respectivos embeddings ao índice."""
        if not texts or embeddings.size == 0:
            return

        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.index.add(embeddings)
        self.texts.extend(texts)

    def search(self, query_embedding: np.ndarray, top_k: int = 4) -> list[str]:
        """Busca os top_k textos mais semelhantes ao vetor da consulta."""
        if self.index.ntotal == 0:
            return []

        query_embedding = np.ascontiguousarray(query_embedding, dtype=np.float32)
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        k = min(top_k, self.index.ntotal)
        distances, indices = self.index.search(query_embedding, k)

        results = []
        for idx in indices[0]:
            if 0 <= idx < len(self.texts):
                results.append(self.texts[idx])

        return results

    def clear(self) -> None:
        """Limpa o índice e a lista de textos."""
        self.index = faiss.IndexFlatIP(self.dimension)
        self.texts = []

    def __len__(self) -> int:
        return self.index.ntotal

