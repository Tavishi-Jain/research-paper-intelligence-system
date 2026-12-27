from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation import evaluate


def main() -> None:
    benchmark_path = Path("data/evaluation_queries.json")
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))

    ranked_results = []
    for item in benchmark["queries"]:
        relevant = item["relevant_paper_ids"]
        # This fixture demonstrates metric behavior only. It does not represent
        # measured retrieval quality for the Hugging Face corpus.
        ranked_results.append({
            "query": item["query"],
            "ranked_paper_ids": relevant,
        })

    queries = {
        item["query"]: set(item["relevant_paper_ids"])
        for item in benchmark["queries"]
    }
    metrics = evaluate(ranked_results, queries, k=5)
    print(json.dumps({
        "scope": "deterministic metric fixture",
        "metrics": metrics,
        "limitations": [
            "Not a benchmark of the real Hugging Face corpus.",
            "Synthetic relevance labels are not manually judged paper results.",
            "No SentenceTransformer/FAISS retrieval was run for this fixture.",
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
