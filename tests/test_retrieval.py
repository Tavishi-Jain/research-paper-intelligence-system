import numpy as np

from src.embeddings import EmbeddingProvider
from src.retrieval import RetrievalService


class FixedProvider(EmbeddingProvider):
    def encode(self, texts):
        text = texts[0].lower()
        if "vision" in text:
            return np.array([[1.0, 0.0]], dtype="float32")
        return np.array([[0.0, 1.0]], dtype="float32")


def test_retrieval_returns_traceable_metadata():
    documents = [
        {"paper_id": "vision-1", "title": "Vision Transformer", "abstract": "A vision model"},
        {"paper_id": "graph-1", "title": "Graph Neural Network", "abstract": "A graph model"},
    ]
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32")
    service = RetrievalService(documents, embeddings, FixedProvider())

    results = service.search("vision", k=1)

    assert results[0]["paper_id"] == "vision-1"
    assert results[0]["title"] == "Vision Transformer"
    assert "score" in results[0]


def test_invalid_query_is_rejected():
    service = RetrievalService([], np.empty((0, 2)), FixedProvider())

    try:
        service.search("  ")
    except ValueError as exc:
        assert "non-empty" in str(exc)
    else:
        raise AssertionError("Expected ValueError")

