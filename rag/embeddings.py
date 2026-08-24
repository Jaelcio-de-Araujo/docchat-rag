import os
import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """Modelo local de geração de embeddings vetoriais."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        try:
            self.model = SentenceTransformer(model_name)
        except Exception:
            # Fallback para carregar direto do cache local se estiver offline
            self.model = SentenceTransformer(model_name, local_files_only=True)

        if hasattr(self.model, "get_embedding_dimension"):
            self.dimension = self.model.get_embedding_dimension()
        else:
            self.dimension = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str] | str) -> np.ndarray:
        """Gera vetores normalizados (adequados para similaridade por cosseno)."""
        if isinstance(texts, str):
            texts = [texts]

        embeddings = self.model.encode(texts, normalize_embeddings=True)
        return np.array(embeddings, dtype=np.float32)