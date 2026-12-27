from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from src.data import corpus_fingerprint


class VectorIndex:
    def __init__(
        self,
        artifact_dir: str | Path,
        embedding_model: str,
        embedding_dimension: int,
        corpus_documents: Iterable[Mapping[str, object]],
    ):
        self.artifact_dir = Path(artifact_dir)
        self.embedding_model = embedding_model
        self.embedding_dimension = embedding_dimension
        self.corpus_fingerprint = corpus_fingerprint(corpus_documents)
        self.embedding_path = self.artifact_dir / "paper_embeddings.npy"
        self.index_path = self.artifact_dir / "paper_faiss.index"
        self.manifest_path = self.artifact_dir / "index_manifest.json"
        self.index = None
        self.embeddings: np.ndarray | None = None

    def is_compatible(self) -> bool:
        if not all(
            path.exists()
            for path in (self.embedding_path, self.index_path, self.manifest_path)
        ):
            return False
        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return False
        if manifest.get("embedding_model") != self.embedding_model:
            return False
        if manifest.get("embedding_dimension") != self.embedding_dimension:
            return False
        if manifest.get("corpus_fingerprint") != self.corpus_fingerprint:
            return False
        embeddings = np.load(self.embedding_path, allow_pickle=False)
        if embeddings.ndim != 2 or embeddings.shape[1] != self.embedding_dimension:
            return False
        if manifest.get("record_count") != int(embeddings.shape[0]):
            return False
        return True

    def build(self, embeddings: np.ndarray) -> None:
        try:
            import faiss
        except ImportError as exc:
            raise RuntimeError("faiss-cpu is required. Install project dependencies first.") from exc

        embeddings = np.asarray(embeddings, dtype="float32")
        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a two-dimensional array")
        if embeddings.shape[0] == 0:
            raise ValueError("Cannot build an index for an empty corpus")
        if embeddings.shape[1] != self.embedding_dimension:
            raise ValueError(
                f"Embedding dimension {embeddings.shape[1]} does not match "
                f"expected dimension {self.embedding_dimension}"
            )

        faiss.normalize_L2(embeddings)
        index = faiss.IndexFlatIP(self.embedding_dimension)
        index.add(embeddings)
        if index.ntotal != embeddings.shape[0]:
            raise RuntimeError("FAISS index record count does not match embeddings")

        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        np.save(self.embedding_path, embeddings)
        faiss.write_index(index, str(self.index_path))
        manifest = {
            "embedding_model": self.embedding_model,
            "embedding_dimension": self.embedding_dimension,
            "record_count": int(embeddings.shape[0]),
            "corpus_fingerprint": self.corpus_fingerprint,
            "index_type": "IndexFlatIP",
        }
        self.manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        self.embeddings = embeddings
        self.index = index

    def load(self) -> None:
        if not self.is_compatible():
            raise ValueError(
                "Cached vector artifacts are missing or incompatible; rebuild the index"
            )
        import faiss

        self.embeddings = np.load(self.embedding_path, allow_pickle=False)
        self.index = faiss.read_index(str(self.index_path))
