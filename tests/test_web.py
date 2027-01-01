from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.config import Settings
from src.web import run_search


class FakeRetrieval:
    def __init__(self):
        self.calls = []
        self.results = [{
            "paper_id": "paper-1",
            "title": "A Paper",
            "abstract": "Abstract text.",
            "score": 0.9,
        }]

    def search(self, question, k):
        self.calls.append((question, k))
        return self.results


def make_settings(api_key=None):
    return Settings(
        groq_api_key=api_key,
        groq_model="model",
        groq_timeout_seconds=1,
        groq_max_retries=0,
    )


def test_search_returns_sources_without_an_llm_answer():
    retrieval = FakeRetrieval()

    results, answer = run_search(
        retrieval,
        "graph learning",
        3,
        make_settings(),
        generate_answer=True,
    )

    assert retrieval.calls == [("graph learning", 3)]
    assert results == retrieval.results
    assert answer is None


def test_search_generates_an_answer_only_when_key_is_configured(monkeypatch):
    retrieval = FakeRetrieval()
    calls = []

    class FakeAnswerGenerator:
        def __init__(self, settings):
            calls.append(("init", settings.groq_api_key))

        def generate(self, question, results):
            calls.append(("generate", question, results))
            return "Answer with [Source 1]."

    monkeypatch.setattr("src.web.GroqAnswerGenerator", FakeAnswerGenerator)

    results, answer = run_search(
        retrieval,
        "graph learning",
        3,
        make_settings("configured-key"),
        generate_answer=True,
    )

    assert results == retrieval.results
    assert answer == "Answer with [Source 1]."
    assert calls == [
        ("init", "configured-key"),
        ("generate", "graph learning", retrieval.results),
    ]


def test_streamlit_ui_shows_search_and_disables_llm_without_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("src.config.ENV_FILE", Path("missing-test-env"))

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(app_path).run()

    assert not app.exception
    assert app.text_input[0].label == "Research query"
    assert app.checkbox[0].label == "Generate an optional answer from retrieved abstracts"
    assert app.checkbox[0].proto.disabled
