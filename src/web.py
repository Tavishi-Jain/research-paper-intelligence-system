from __future__ import annotations

from src.config import Settings
from src.llm import GroqAnswerGenerator
from src.retrieval import RetrievalService


def run_search(
    retrieval: RetrievalService,
    question: str,
    k: int,
    settings: Settings,
    generate_answer: bool = False,
) -> tuple[list[dict[str, object]], str | None]:
    results = retrieval.search(question, k=k)
    if generate_answer and settings.groq_api_key:
        answer = GroqAnswerGenerator(settings).generate(question, results)
        return results, answer
    return results, None
