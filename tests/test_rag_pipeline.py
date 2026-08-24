import os
from io import BytesIO
import unittest

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from rag.chunker import split_text
from rag.document_loader import load_document
from rag.embeddings import EmbeddingModel
from rag.generator import Generator
from rag.retriever import Retriever
from rag.vector_store import VectorStore


class TestRAGPipeline(unittest.TestCase):

    def test_chunker_basic(self):
        text = "A" * 1500
        chunks = split_text(text, chunk_size=500, overlap=100)
        self.assertTrue(len(chunks) >= 3)
        self.assertEqual(split_text(""), [])
        self.assertEqual(split_text("   "), [])

    def test_chunker_overlap_edge_case(self):
        text = "Hello world test text for chunker."
        chunks = split_text(text, chunk_size=10, overlap=10)
        self.assertTrue(len(chunks) > 0)

    def test_document_loader_txt_buffer(self):
        raw_bytes = BytesIO("Conteudo de teste do documento.\nSegunda linha.".encode("utf-8"))
        raw_bytes.name = "sample.txt"
        text = load_document(raw_bytes, filename="sample.txt")
        self.assertIn("Conteudo de teste", text)

    def test_vector_store_and_embeddings(self):
        embedding_model = EmbeddingModel()
        vector_store = VectorStore(dimension=embedding_model.dimension)

        documents = [
            "Python is a high-level general-purpose programming language.",
            "Photosynthesis is a biological process used by plants to synthesize nutrients from light.",
            "Vector databases store embeddings for efficient high-dimensional similarity search.",
        ]

        embeddings = embedding_model.encode(documents)
        vector_store.add_texts(documents, embeddings)

        self.assertEqual(len(vector_store), 3)

        retriever = Retriever(vector_store, embedding_model, top_k=1)
        results = retriever.retrieve("How do green plants turn sunlight into energy?")

        self.assertEqual(len(results), 1)
        self.assertIn("Photosynthesis", results[0])

    def test_generator_validation(self):
        with self.assertRaises(ValueError):
            Generator(api_key="")


if __name__ == "__main__":
    unittest.main()
