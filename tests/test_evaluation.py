from src.evaluation import (
    ndcg_at_k,
    reciprocal_rank,
    recall_at_k,
    precision_at_k,
)


def test_retrieval_metrics():
    relevant = {"paper-a", "paper-b"}
    ranked = ["paper-x", "paper-a", "paper-c", "paper-b"]

    assert precision_at_k(relevant, ranked, 4) == 0.5
    assert recall_at_k(relevant, ranked, 4) == 1.0
    assert reciprocal_rank(relevant, ranked) == 0.5
    assert ndcg_at_k(relevant, ranked, 4) > 0.0

