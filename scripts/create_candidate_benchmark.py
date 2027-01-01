from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Settings
from src.data import load_hugging_face_corpus


QUERIES = [
    "vision transformers for image classification",
    "graph neural networks for node classification",
    "reinforcement learning for robotics",
    "deep learning for medical image analysis",
    "large language models instruction tuning",
    "contrastive learning for visual representation",
    "federated learning for privacy preservation",
    "diffusion models for image synthesis",
    "adversarial robustness in neural networks",
    "self-supervised learning for computer vision",
    "neural architecture search",
    "explainable machine learning",
    "knowledge graph completion",
    "time series forecasting with deep learning",
    "few-shot learning for natural language processing",
    "domain adaptation for sentiment analysis",
    "graph representation learning",
    "causal discovery with machine learning",
    "uncertainty estimation in deep neural networks",
    "multimodal learning for vision and language",
    "speech recognition with transformer models",
    "privacy-preserving machine learning",
    "continual learning for neural networks",
    "protein structure prediction with deep learning",
    "efficient transformer inference",
    "fairness in machine learning",
    "recommendation systems using graph neural networks",
    "active learning for data annotation",
    "neural machine translation",
    "object detection in autonomous driving",
]

STOP_WORDS = {"a", "an", "and", "for", "in", "of", "on", "the", "to", "with"}


def _tokens(text: object) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", str(text).casefold())
        if token not in STOP_WORDS
    }


def build_candidate_benchmark(
    documents: list[dict[str, object]],
    candidate_count: int = 5,
    corpus_sample_size: int | None = None,
    dataset_name: str | None = None,
) -> dict[str, object]:
    queries = []
    for query in QUERIES:
        query_tokens = _tokens(query)
        ranked = []
        for position, document in enumerate(documents):
            title_matches = len(query_tokens & _tokens(document["title"]))
            abstract_matches = len(query_tokens & _tokens(document["abstract"]))
            score = 3 * title_matches + abstract_matches
            if score:
                ranked.append((score, position, document))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        candidates = [
            {
                "paper_id": str(document["paper_id"]),
                "title": str(document["title"]),
            }
            for _, _, document in ranked[:candidate_count]
        ]
        queries.append({
            "query": query,
            "label_status": "UNVERIFIED",
            "relevant_paper_ids": [paper["paper_id"] for paper in candidates],
            "candidate_papers": candidates,
        })

    return {
        "benchmark_scope": (
            "Exploratory candidate labels from lexical matching against the configured "
            "corpus sample; candidate relevance has not been human-verified."
        ),
        "dataset_name": dataset_name,
        "candidate_generation_method": (
            "Candidate papers are ranked by token overlap, with title matches weighted "
            "above abstract matches. This is candidate generation, not relevance judgment."
        ),
        "label_status": "UNVERIFIED",
        "corpus_sample_size": (
            len(documents) if corpus_sample_size is None else corpus_sample_size
        ),
        "queries": queries,
    }


def main() -> None:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(
        description="Generate UNVERIFIED candidate labels from the configured corpus."
    )
    parser.add_argument("--sample-size", type=int, default=settings.sample_size)
    parser.add_argument(
        "--output",
        default="data/real_retrieval_benchmark.json",
        help="Output path; this replaces existing benchmark labels.",
    )
    args = parser.parse_args()
    if args.sample_size <= 0:
        parser.error("--sample-size must be greater than zero")

    documents = load_hugging_face_corpus(
        settings.dataset_name,
        args.sample_size,
    )
    benchmark = build_candidate_benchmark(
        documents,
        corpus_sample_size=args.sample_size,
        dataset_name=settings.dataset_name,
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(benchmark, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {len(benchmark['queries'])} queries with candidate labels marked "
        f"UNVERIFIED to {output_path}."
    )


if __name__ == "__main__":
    main()
