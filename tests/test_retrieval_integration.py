import numpy as np

from src.embeddings import EmbeddingProvider
from src.retrieval import RetrievalService


class FixedProvider(EmbeddingProvider):
    def encode(self, texts):
        del texts
        return np.array([[1.0, 0.0]], dtype="float32")


def test_retrieval_accepts_a_persisted_style_faiss_index():
    faiss = __import__("faiss")
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32")
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(2)
    index.add(embeddings)
    documents = [
        {"paper_id": "a", "title": "A", "abstract": "First"},
        {"paper_id": "b", "title": "B", "abstract": "Second"},
    ]

    service = RetrievalService(
        documents,
        embeddings,
        FixedProvider(),
        faiss_index=index,
    )
    results = service.search("a", k=2)

    assert [result["paper_id"] for result in results][:1] == ["a"]
