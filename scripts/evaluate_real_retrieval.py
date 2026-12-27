from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Settings
from src.data import load_hugging_face_corpus
from src.embeddings import EmbeddingProvider
from src.index import VectorIndex
from src.evaluation import evaluate
from src.retrieval import RetrievalService


def main() -> None:
    settings = Settings.from_env()
    benchmark_path = Path("data/real_retrieval_benchmark.json")
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))

    documents = load_hugging_face_corpus(settings.dataset_name, settings.sample_size)
    provider = EmbeddingProvider(settings.embedding_model)
    vector = VectorIndex(
        artifact_dir="artifacts",
        embedding_model=settings.embedding_model,
        embedding_dimension=384,
        corpus_documents=documents,
    )
    if not vector.is_compatible():
        raise RuntimeError("Artifacts are missing or incompatible")
    vector.load()
    if vector.embeddings is None or vector.index is None:
        raise RuntimeError("Persisted artifacts did not load")

    retrieval = RetrievalService(documents, vector.embeddings, provider, vector.index)
    ranked_results = []
    queries = {}

    for item in benchmark["queries"]:
        query = item["query"]
        relevant = set(item["relevant_paper_ids"])
        queries[query] = relevant
        results = retrieval.search(query, k=5)
        ranked_results.append({
            "query": query,
            "ranked_paper_ids": [str(result["paper_id"]) for result in results],
        })
        print(f"\nQuery: {query}")
        for position, result in enumerate(results, start=1):
            verdict = "relevant" if result["paper_id"] in relevant else "not labelled relevant"
            print(
                f"{position}. {result['title']} "
                f"({result['paper_id']}) [{verdict}]"
            )

    metrics = evaluate(ranked_results, queries, k=5)
    print("\n" + json.dumps({
        "scope": "manual judgments on returned real-corpus papers",
        "metrics": metrics,
        "limitations": benchmark["limitations"],
    }, indent=2))


if __name__ == "__main__":
    main()
