"""Tests deterministas de embeddings (Matryoshka) y recuperación (backend fake)."""

from __future__ import annotations

import numpy as np

from rag_multimodal import embed, retrieve


# --- Matryoshka ------------------------------------------------------------- #
def test_matryoshka_truncates_and_normalizes():
    out = embed.matryoshka([3.0, 4.0, 10.0, 10.0], dim=2)
    assert len(out) == 2
    assert np.isclose(np.linalg.norm(out), 1.0)
    # 3,4 normalizado -> 0.6, 0.8
    assert np.allclose(out, [0.6, 0.8])


def test_matryoshka_none_keeps_native_dim():
    out = embed.matryoshka([1.0, 0.0, 0.0], dim=None)
    assert len(out) == 3
    assert np.isclose(np.linalg.norm(out), 1.0)


def test_matryoshka_dim_larger_than_native_ignored():
    out = embed.matryoshka([1.0, 0.0], dim=10)
    assert len(out) == 2


# --- derive_collection_at_dim (barrido Matryoshka sin API) ------------------ #
def test_derive_collection_truncates_indexed_vectors():
    chromadb = __import__("pytest").importorskip("chromadb")
    from rag_multimodal import index

    client = chromadb.EphemeralClient()
    src = client.get_or_create_collection("src", metadata={"hnsw:space": "cosine"})
    # Vectores nativos de 4 dims.
    src.add(
        ids=["a", "b"],
        embeddings=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
        documents=["da", "db"],
        metadatas=[{"rec_id": "a"}, {"rec_id": "b"}],
    )
    derived = index.derive_collection_at_dim(source=src, dim=2)
    assert derived.count() == 2
    assert index.collection_dim(derived) == 2  # truncado a 2 dims, sin re-embeber


# --- retrieve --------------------------------------------------------------- #
class _FakeBackend:
    name = "fake"

    def embed_text(self, text, is_query=False):
        return [1.0, 0.0]

    def embed_image(self, path):
        return [0.0, 1.0]


class _FakeChroma:
    """Devuelve resultados fijos en el formato de Chroma."""

    def __init__(self, rows):
        # rows: lista de (doc, meta, dist) YA ordenada por distancia ascendente
        self._rows = rows

    def query(self, query_embeddings, n_results):
        rows = self._rows[:n_results]
        return {
            "documents": [[d for d, _, _ in rows]],
            "metadatas": [[m for _, m, _ in rows]],
            "distances": [[dist for _, _, dist in rows]],
        }


def _rows():
    return [
        ("texto A", {"rec_id": "1-1", "guide": "G1", "guidid": 1, "step": 1, "modality": "text"}, 0.1),
        ("texto B", {"rec_id": "1-2", "guide": "G1", "guidid": 1, "step": 2, "modality": "text"}, 0.2),
        ("texto C", {"rec_id": "2-1", "guide": "G2", "guidid": 2, "step": 1, "modality": "text"}, 0.3),
    ]


def test_retrieve_respects_k_and_order(monkeypatch):
    monkeypatch.setattr(embed, "get_backend", lambda *a, **k: _FakeBackend())
    hits = retrieve.retrieve(collection=_FakeChroma(_rows()), query_text="x", k=2)
    assert len(hits) == 2
    assert [h.rec_id for h in hits] == ["1-1", "1-2"]
    assert hits[0].distance <= hits[1].distance


def test_retrieve_dedup_by_guide(monkeypatch):
    monkeypatch.setattr(embed, "get_backend", lambda *a, **k: _FakeBackend())
    hits = retrieve.retrieve(collection=_FakeChroma(_rows()), query_text="x", k=2,
                             dedup_by_guide=True)
    # G1 aparece una sola vez -> [G1, G2]
    assert [h.metadata["guidid"] for h in hits] == [1, 2]


def test_query_vector_fuses_image_and_text(monkeypatch):
    monkeypatch.setattr(embed, "get_backend", lambda *a, **k: _FakeBackend())
    v = retrieve._query_vector(image_path="p.jpg", query_text="x")
    # promedio de [1,0] y [0,1] -> [.5,.5] normalizado -> ~[.707,.707]
    assert np.allclose(v, [0.7071, 0.7071], atol=1e-3)


def test_retrieve_requires_a_query(monkeypatch):
    monkeypatch.setattr(embed, "get_backend", lambda *a, **k: _FakeBackend())
    import pytest
    with pytest.raises(ValueError):
        retrieve.retrieve(collection=_FakeChroma(_rows()))
