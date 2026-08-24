from rag.embeddings import EmbeddingModel
from rag.vector_store import VectorStore


class Retriever:
    """Recuperador de contexto relevante para uma pergunta."""

    def __init__(self, vector_store: VectorStore, embedding_model: EmbeddingModel, top_k: int = 4):
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.top_k = top_k

    def retrieve(self, query: str, top_k: int | None = None) -> list[str]:
        """Gera embedding da pergunta e busca os trechos mais relevantes."""
        if not query or not query.strip():
            return []

        k = top_k if top_k is not None else self.top_k
        query_vec = self.embedding_model.encode(query)
        return self.vector_store.search(query_vec, top_k=k)