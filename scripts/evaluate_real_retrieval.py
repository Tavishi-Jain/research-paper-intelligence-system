from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cli import prepare
from src.config import Settings
from src.evaluation import evaluate
from src.retrieval import RetrievalService


def main() -> None:
    settings = Settings.from_env()
    benchmark_path = Path("data/real_retrieval_benchmark.json")
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval against candidate labels, not verified judgments."
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=int(benchmark["corpus_sample_size"]),
    )
    parser.add_argument("--artifact-dir", default="artifacts")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    if args.sample_size <= 0 or args.k <= 0:
        parser.error("--sample-size and --k must be greater than zero")
    if len(benchmark["queries"]) < 30:
        raise ValueError("The benchmark must contain at least 30 queries")

    documents, provider, vector = prepare(args.sample_size, args.artifact_dir)
    if vector.embeddings is None or vector.index is None:
        raise RuntimeError("Prepared vector index is not available")
    retrieval = RetrievalService(documents, vector.embeddings, provider, vector.index)
    document_ids = {str(document["paper_id"]) for document in documents}
    ranked_results: list[dict[str, object]] = []
    queries = {}
    statuses = []

    for item in benchmark["queries"]:
        query = item["query"]
        relevant = set(item["relevant_paper_ids"])
        if not relevant:
            raise ValueError(f"Benchmark query has no candidate labels: {query}")
        missing_ids = relevant - document_ids
        if missing_ids:
            raise ValueError(
                f"Candidate IDs are absent from the loaded corpus for query: {query}"
            )
        queries[query] = relevant
        statuses.append(item["label_status"])
        results = retrieval.search(query, k=args.k)
        ranked_results.append({
            "query": query,
            "ranked_paper_ids": [str(result["paper_id"]) for result in results],
        })
        print(f"\nQuery: {query}")
        for position, result in enumerate(results, start=1):
            verdict = (
                "candidate match (label unverified)"
                if result["paper_id"] in relevant
                else "not in candidate labels"
            )
            print(
                f"{position}. {result['title']} "
                f"({result['paper_id']}) [{verdict}]"
            )

    metrics = evaluate(ranked_results, queries, k=args.k)
    labels_verified = bool(statuses) and all(status == "VERIFIED" for status in statuses)
    if not labels_verified:
        print(
            "\nNOT FINAL: candidate relevance labels are UNVERIFIED. "
            "Review and verify every label before reporting these metrics."
        )
    print(json.dumps({
        "evaluation_status": "VERIFIED_LABELS" if labels_verified else "NOT_FINAL_UNVERIFIED_LABELS",
        "label_statuses": sorted(set(statuses)),
        "metrics_final": labels_verified,
        "k": args.k,
        "metrics": {
            f"precision_at_{args.k}": metrics["precision_at_k"],
            f"recall_at_{args.k}": metrics["recall_at_k"],
            "mrr": metrics["mrr"],
        },
        "query_count": len(ranked_results),
        "dataset_name": benchmark["dataset_name"],
        "benchmark_scope": benchmark["benchmark_scope"],
        "candidate_generation_method": benchmark["candidate_generation_method"],
    }, indent=2))


if __name__ == "__main__":
    main()
