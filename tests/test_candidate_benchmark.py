import json
from pathlib import Path

from scripts.create_candidate_benchmark import QUERIES, build_candidate_benchmark


def test_candidate_benchmark_contains_unverified_candidates_for_each_query():
    documents = [
        {
            "paper_id": f"paper-{position}",
            "title": query,
            "abstract": query,
        }
        for position, query in enumerate(QUERIES)
    ]

    benchmark = build_candidate_benchmark(documents)

    assert len(benchmark["queries"]) >= 30
    assert all(item["label_status"] == "UNVERIFIED" for item in benchmark["queries"])
    assert all(item["candidate_papers"] for item in benchmark["queries"])
    assert all(
        item["relevant_paper_ids"]
        == [paper["paper_id"] for paper in item["candidate_papers"]]
        for item in benchmark["queries"]
    )


def test_checked_in_benchmark_marks_candidates_unverified():
    benchmark = json.loads(
        Path("data/real_retrieval_benchmark.json").read_text(encoding="utf-8")
    )

    assert len(benchmark["queries"]) >= 30
    assert benchmark["label_status"] == "UNVERIFIED"
    assert benchmark["dataset_name"] == "CShorten/ML-ArXiv-Papers"
    assert all(item["label_status"] == "UNVERIFIED" for item in benchmark["queries"])
    assert all(item["candidate_papers"] for item in benchmark["queries"])
    assert all(
        item["relevant_paper_ids"]
        == [paper["paper_id"] for paper in item["candidate_papers"]]
        for item in benchmark["queries"]
    )
