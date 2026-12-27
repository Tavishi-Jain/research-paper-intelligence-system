from src.data import corpus_fingerprint


def test_corpus_fingerprint_changes_when_document_changes():
    first = [{
        "paper_id": "a",
        "title": "One",
        "abstract": "Abstract",
    }]
    second = [{
        "paper_id": "b",
        "title": "One",
        "abstract": "Changed",
    }]

    assert corpus_fingerprint(first) != corpus_fingerprint(second)

