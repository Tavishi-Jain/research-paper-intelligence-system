from src.config import Settings
from src.llm import build_grounded_prompt, GroqAnswerGenerator


def test_missing_context_prompt_forbids_invention():
    prompt = build_grounded_prompt("What does this prove?", [])

    assert "insufficient" in prompt
    assert "Do not invent" in prompt


def test_grounded_prompt_includes_citation_instruction_and_sources():
    results = [{
        "paper_id": "paper-a",
        "title": "A Study",
        "abstract": "The experiment found an improvement.",
    }]

    prompt = build_grounded_prompt("What was found?", results)

    assert "[Source 1]" in prompt
    assert "paper-a" in prompt
    assert "Cite sources" in prompt


def test_missing_api_key_returns_clear_error():
    settings = Settings(
        groq_api_key=None,
        groq_model="llama-test",
        groq_timeout_seconds=1,
        groq_max_retries=0,
    )
    generator = GroqAnswerGenerator(settings)

    try:
        generator.generate("Question", [])
    except RuntimeError as exc:
        assert "GROQ_API_KEY" in str(exc)
    else:
        raise AssertionError("Expected RuntimeError")
