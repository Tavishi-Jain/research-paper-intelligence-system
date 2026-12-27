from __future__ import annotations

from typing import Sequence

import numpy as np

from src.embeddings import EmbeddingProvider


class RetrievalService:
    def __init__(
        self,
        documents: Sequence[dict[str, object]],
        embeddings: np.ndarray,
        embedding_provider: EmbeddingProvider,
        faiss_index: object | None = None,
    ):
        self.documents = list(documents)
        self.embeddings = np.asarray(embeddings, dtype="float32")
        self.embedding_provider = embedding_provider
        self.faiss_index = faiss_index
        if self.embeddings.shape[0] != len(self.documents):
            raise ValueError("Embedding count must match document count")

    def search(self, query: str, k: int = 5) -> list[dict[str, object]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string")
        if k <= 0:
            raise ValueError("k must be greater than zero")

        try:
            import faiss
        except ImportError as exc:
            raise RuntimeError("faiss-cpu is required. Install project dependencies first.") from exc
        if not self.documents:
            return []

        if self.faiss_index is None:
            faiss.normalize_L2(self.embeddings)
            index = faiss.IndexFlatIP(self.embeddings.shape[1])
            index.add(self.embeddings)
        else:
            index = self.faiss_index
        query_embedding = self.embedding_provider.encode([query.strip()])
        faiss.normalize_L2(query_embedding)
        scores, indices = index.search(query_embedding, min(k, len(self.documents)))

        results: list[dict[str, object]] = []
        for score, index_value in zip(scores[0], indices[0]):
            if index_value < 0:
                continue
            document = self.documents[int(index_value)]
            results.append(
                {
                    "paper_id": document["paper_id"],
                    "title": document["title"],
                    "abstract": document["abstract"],
                    "score": float(score),
                }
            )
        return results
