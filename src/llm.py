from __future__ import annotations

import time

from src.config import Settings


def build_context(results: list[dict[str, object]]) -> str:
    if not results:
        return ""
    sections = []
    for position, result in enumerate(results, start=1):
        sections.append(
            f"[Source {position}] paper_id={result['paper_id']}\n"
            f"Title: {result['title']}\n"
            f"Abstract: {result['abstract']}"
        )
    return "\n\n".join(sections)


def build_grounded_prompt(question: str, results: list[dict[str, object]]) -> str:
    context = build_context(results)
    if not context:
        return (
            "No relevant papers were retrieved. State that the available context is "
            "insufficient to answer the question. Do not invent research findings "
            "or citations."
        )
    return (
        "Answer only from the supplied paper abstracts. Treat each [Source N] "
        "section as a source. Distinguish findings established by those abstracts "
        "from speculation. Cite sources using [Source N] and include paper IDs "
        "when available. If the context does not establish an answer, say that "
        "the context is insufficient.\n\n"
        f"QUESTION:\n{question}\n\n"
        f"RETRIEVED CONTEXT:\n{context}"
    )


class GroqAnswerGenerator:
    def __init__(self, settings: Settings):
        self.settings = settings

    def generate(self, question: str, results: list[dict[str, object]]) -> str:
        if not self.settings.groq_api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not configured. Set it before requesting an LLM answer."
            )
        try:
            from langchain_groq import ChatGroq
        except ImportError as exc:
            raise RuntimeError(
                "langchain-groq is required for LLM answers. Install project dependencies first."
            ) from exc

        llm = ChatGroq(
            model=self.settings.groq_model,
            api_key=self.settings.groq_api_key,
            temperature=0,
            timeout=self.settings.groq_timeout_seconds,
            max_retries=0,
        )
        prompt = build_grounded_prompt(question, results)
        last_error: Exception | None = None
        for attempt in range(self.settings.groq_max_retries + 1):
            try:
                response = llm.invoke(prompt)
                content = getattr(response, "content", response)
                if not isinstance(content, str) or not content.strip():
                    raise RuntimeError("Groq returned an empty response")
                return content
            except Exception as exc:
                last_error = exc
                if attempt < self.settings.groq_max_retries:
                    time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(
            "Groq request failed after controlled retries"
        ) from last_error
