"""Tests deterministas de métricas y recuperación (con backend de embeddings fake)."""

from __future__ import annotations

import pytest

from rag_multimodal import evaluate


# --- ANLS / Levenshtein ----------------------------------------------------- #
def test_levenshtein_basics():
    assert evaluate.levenshtein("gato", "gato") == 0
    assert evaluate.levenshtein("gato", "pato") == 1
    assert evaluate.levenshtein("", "abc") == 3


def test_normalized_levenshtein_bounds():
    assert evaluate.normalized_levenshtein("abc", "abc") == 0.0
    assert evaluate.normalized_levenshtein("abc", "xyz") == 1.0


def test_anls_exact_match():
    assert evaluate.anls_score("Paris", ["paris"]) == 1.0


def test_anls_below_threshold_is_zero():
    # predicción totalmente distinta -> NLS=1 -> score 0
    assert evaluate.anls_score("zzzzz", ["battery"]) == 0.0


def test_anls_takes_best_of_multiple_golds():
    score = evaluate.anls_score("color", ["colour", "shade"])
    assert 0.5 < score < 1.0


def test_anls_empty_golds():
    assert evaluate.anls_score("anything", []) == 0.0


# --- Recall@k / MRR del Plano 1 con una colección y backend fake ------------ #
class _FakeBackend:
    """Embeddings deterministas: cada id mapea a un one-hot; imagen y texto coinciden."""

    name = "fake"
    dim = 4

    def __init__(self, mapping):
        self._mapping = mapping

    def embed_image(self, path):  # path = rec_id en el test
        return self._mapping[path]


class _FakeCollection:
    """Mini-Chroma: query devuelve los rec_ids de texto ordenados por distancia."""

    def __init__(self, text_vectors):
        # text_vectors: {rec_id: vector}
        self._tv = text_vectors

    def query(self, query_embeddings, n_results, where=None):
        import numpy as np

        q = np.asarray(query_embeddings[0], dtype=float)
        scored = sorted(
            self._tv.items(),
            key=lambda kv: float(np.linalg.norm(q - np.asarray(kv[1], dtype=float))),
        )
        top = scored[:n_results]
        return {"metadatas": [[{"rec_id": rid, "modality": "text"} for rid, _ in top]]}


def test_recall_mrr_perfect(monkeypatch):
    # 3 registros; la foto de cada uno apunta exactamente a su texto.
    vecs = {"a": [1, 0, 0, 0], "b": [0, 1, 0, 0], "c": [0, 0, 1, 0]}
    records = [{"id": k, "image": k} for k in vecs]  # image=path=rec_id
    monkeypatch.setattr(evaluate.embed, "get_backend", lambda *a, **k: _FakeBackend(vecs))

    m = evaluate.recall_mrr_myfixit(records, collection=_FakeCollection(vecs), ks=(1, 5, 10),
                                    use_indexed_vectors=False)
    assert m["recall@1"] == 1.0
    assert m["mrr"] == 1.0
    assert m["n"] == 3


def test_recall_mrr_target_not_top1(monkeypatch):
    # La foto de 'a' es idéntica al TEXTO de 'b' -> orden b, c, a. 'a' queda rank 3.
    text_vecs = {"a": [10, 0, 0, 0], "b": [0, 1, 0, 0], "c": [0, 0, 1, 0]}
    img_vecs = {"a": [0, 1, 0, 0]}
    records = [{"id": "a", "image": "a"}]
    monkeypatch.setattr(evaluate.embed, "get_backend", lambda *a, **k: _FakeBackend(img_vecs))

    m = evaluate.recall_mrr_myfixit(records, collection=_FakeCollection(text_vecs), ks=(1, 5),
                                    use_indexed_vectors=False)
    assert m["recall@1"] == 0.0          # 'a' no es el más cercano
    assert m["recall@5"] == 1.0          # pero sí aparece dentro del top-5 (rank 3)
    assert m["mrr"] == round(1 / 3, 4)   # 1/rank = 1/3


def test_recall_mrr_requires_images():
    with pytest.raises(ValueError):
        evaluate.recall_mrr_myfixit([{"id": "a", "image": None}])
