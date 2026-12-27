from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import Settings
from src.data import load_hugging_face_corpus
from src.embeddings import EmbeddingProvider
from src.index import VectorIndex
from src.llm import GroqAnswerGenerator
from src.retrieval import RetrievalService


def prepare(
    sample_size: int,
    artifact_dir: str,
) -> tuple[list[dict[str, object]], object, object]:
    settings = Settings.from_env()
    documents = load_hugging_face_corpus(settings.dataset_name, sample_size)
    provider = EmbeddingProvider(settings.embedding_model)
    vector = VectorIndex(
        artifact_dir=artifact_dir,
        embedding_model=settings.embedding_model,
        embedding_dimension=384,
        corpus_documents=documents,
    )
    if vector.is_compatible():
        vector.load()
    else:
        embeddings = provider.encode([str(document["paper_text"]) for document in documents])
        vector.build(embeddings)
    if vector.index is None or vector.embeddings is None:
        raise RuntimeError("Vector index is not available")
    return documents, provider, vector


def print_results(results: list[dict[str, object]]) -> None:
    for position, result in enumerate(results, start=1):
        print(f"{position}. {result['title']} ({result['paper_id']})")
        print(f"   score: {result['score']:.4f}")
        print(f"   {result['abstract'][:320]}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Research Paper Intelligence System"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser("prepare", help="Download and index the corpus")
    prepare_parser.add_argument("--sample-size", type=int, default=15000)
    prepare_parser.add_argument("--artifact-dir", default="artifacts")

    search_parser = subparsers.add_parser("search", help="Search paper abstracts")
    search_parser.add_argument("query")
    search_parser.add_argument("--k", type=int, default=5)
    search_parser.add_argument("--sample-size", type=int, default=15000)
    search_parser.add_argument("--artifact-dir", default="artifacts")

    answer_parser = subparsers.add_parser("answer", help="Generate a grounded Groq answer")
    answer_parser.add_argument("question")
    answer_parser.add_argument("--k", type=int, default=5)
    answer_parser.add_argument("--sample-size", type=int, default=15000)
    answer_parser.add_argument("--artifact-dir", default="artifacts")

    args = parser.parse_args()

    if args.command == "prepare":
        documents, _, vector = prepare(args.sample_size, args.artifact_dir)
        print(json.dumps({
            "documents": len(documents),
            "embedding_dimension": vector.embedding_dimension,
            "manifest": str(vector.manifest_path),
        }, indent=2))
        return

    documents, provider, vector = prepare(args.sample_size, args.artifact_dir)
    if vector.embeddings is None:
        raise RuntimeError("Embeddings are not available")
    retrieval = RetrievalService(documents, vector.embeddings, provider, vector.index)
    results = retrieval.search(args.query if args.command == "search" else args.question, args.k)

    if args.command == "search":
        print_results(results)
        return

    print_results(results)
    print("\nGenerated answer:")
    answer = GroqAnswerGenerator(Settings.from_env()).generate(args.question, results)
    print(answer)


if __name__ == "__main__":
    main()
