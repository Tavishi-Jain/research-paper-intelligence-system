from src.documents import make_paper_id, prepare_documents


def test_prepare_documents_cleans_validates_and_deduplicates():
    records = [
        {"title": "  Vision   Transformer ", "abstract": "A\npaper abstract."},
        {"title": "Vision   Transformer", "abstract": "A paper abstract."},
        {"title": "", "abstract": "Missing title"},
        {"title": "Missing abstract", "abstract": None},
    ]

    documents = prepare_documents(records)

    assert len(documents) == 1
    assert documents[0]["title"] == "Vision Transformer"
    assert documents[0]["abstract"] == "A paper abstract."
    assert documents[0]["paper_id"] == make_paper_id(
        "Vision Transformer", "A paper abstract."
    )

