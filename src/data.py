from __future__ import annotations

from hashlib import sha256
import json
from typing import Iterable, Mapping

from src.documents import prepare_documents


def corpus_fingerprint(documents: Iterable[Mapping[str, object]]) -> str:
    digest = sha256()
    for document in documents:
        payload = json.dumps(
            {
                "paper_id": document["paper_id"],
                "title": document["title"],
                "abstract": document["abstract"],
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def load_hugging_face_corpus(
    dataset_name: str,
    sample_size: int,
    split: str = "train",
) -> list[dict[str, object]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The 'datasets' package is required. Install project dependencies first."
        ) from exc

    dataset = load_dataset(dataset_name, split=split)
    records = [dict(row) for row in list(dataset)[:sample_size]]
    documents = prepare_documents(records)
    return documents
