import json

import numpy as np

from src.index import VectorIndex


def test_build_and_manifest_are_persisted(tmp_path):
    documents = [
        {"paper_id": "a", "title": "A", "abstract": "Alpha"},
    ]
    vector = VectorIndex(tmp_path, "test-model", 3, documents)
    embeddings = np.array([[1.0, 0.0, 0.0]], dtype="float32")

    vector.build(embeddings)

    assert vector.is_compatible()
    assert vector.index is not None
    assert vector.index.ntotal == 1
    manifest = json.loads(vector.manifest_path.read_text(encoding="utf-8"))
    assert manifest["embedding_model"] == "test-model"
    assert manifest["embedding_dimension"] == 3
    assert manifest["record_count"] == 1


def test_incompatible_manifest_is_rejected(tmp_path):
    documents = [{"paper_id": "a", "title": "A", "abstract": "Alpha"}]
    vector = VectorIndex(tmp_path, "test-model", 3, documents)
    vector.build(np.array([[1.0, 0.0, 0.0]], dtype="float32"))
    manifest = json.loads(vector.manifest_path.read_text(encoding="utf-8"))
    manifest["embedding_model"] = "different-model"
    vector.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert not vector.is_compatible()


def test_dimension_mismatch_is_rejected(tmp_path):
    documents = [{"paper_id": "a", "title": "A", "abstract": "Alpha"}]
    vector = VectorIndex(tmp_path, "test-model", 3, documents)

    try:
        vector.build(np.array([[1.0, 0.0]], dtype="float32"))
    except ValueError as exc:
        assert "dimension" in str(exc)
    else:
        raise AssertionError("Expected ValueError")

