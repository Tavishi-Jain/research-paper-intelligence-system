from __future__ import annotations

from typing import Iterable, Mapping, Sequence


def precision_at_k(relevant: set[str], ranked: Sequence[str], k: int) -> float:
    if k <= 0:
        return 0.0
    hits = sum(paper_id in relevant for paper_id in ranked[:k])
    return hits / k


def recall_at_k(relevant: set[str], ranked: Sequence[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(paper_id in relevant for paper_id in ranked[:k])
    return hits / len(relevant)


def reciprocal_rank(relevant: set[str], ranked: Sequence[str]) -> float:
    for position, paper_id in enumerate(ranked, start=1):
        if paper_id in relevant:
            return 1.0 / position
    return 0.0


def dcg(relevances: Sequence[int]) -> float:
    import math

    return sum((2 ** relevance - 1) / math.log2(position + 2) for position, relevance in enumerate(relevances))


def ndcg_at_k(relevant: set[str], ranked: Sequence[str], k: int) -> float:
    gains = [1 if paper_id in relevant else 0 for paper_id in ranked[:k]]
    ideal = [1] * min(k, len(relevant))
    denominator = dcg(ideal)
    if denominator == 0:
        return 0.0
    return dcg(gains) / denominator


def evaluate(
    ranked_results: Iterable[Mapping[str, object]],
    queries: Mapping[str, set[str]],
    k: int = 5,
) -> dict[str, float]:
    rows = list(ranked_results)
    if not rows:
        return {"precision_at_k": 0.0, "recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}

    precisions: list[float] = []
    recalls: list[float] = []
    rr: list[float] = []
    ndcgs: list[float] = []

    for row in rows:
        query = str(row["query"])
        relevant = queries.get(query, set())
        ranked = [str(paper_id) for paper_id in row["ranked_paper_ids"]]
        precisions.append(precision_at_k(relevant, ranked, k))
        recalls.append(recall_at_k(relevant, ranked, k))
        rr.append(reciprocal_rank(relevant, ranked))
        ndcgs.append(ndcg_at_k(relevant, ranked, k))

    count = len(rows)
    return {
        "precision_at_k": sum(precisions) / count,
        "recall_at_k": sum(recalls) / count,
        "mrr": sum(rr) / count,
        "ndcg_at_k": sum(ndcgs) / count,
    }
