"""Smoke test de integración: ingest -> index -> retrieve -> generate.

Usa Chroma REAL (efímero) para validar el cableado (ids con sufijo, metadatos
saneados, query cross-modal), pero con un backend de embeddings FAKE (sin descargar
CLIP) y generación mockeada. Se salta si Chroma no está instalado.
"""

from __future__ import annotations

import numpy as np
import pytest

from rag_multimodal import embed, generate, index, ingest, retrieve

VOCAB = ["battery", "screw", "tab", "hinge", "plastic", "phillips", "remove", "pull"]


class _BowBackend:
    """Embedding bolsa-de-palabras determinista (texto e imagen, mismo espacio)."""

    name = "bow"
    dim = len(VOCAB)

    def _bow(self, text: str):
        t = (text or "").lower()
        v = np.array([t.count(w) for w in VOCAB], dtype=np.float32)
        n = np.linalg.norm(v)
        return (v / n if n > 0 else v).tolist()

    def embed_text(self, text, is_query=False):
        return self._bow(text)

    def embed_image(self, path):
        return self._bow("")  # imagen dummy -> vector nulo (no se asserta)


@pytest.fixture
def collection():
    chromadb = pytest.importorskip("chromadb")
    client = chromadb.EphemeralClient()
    return client.get_or_create_collection("smoke", metadata={"hnsw:space": "cosine"})


def test_end_to_end_wiring(monkeypatch, collection, sample_guide, dummy_image):
    monkeypatch.setattr(embed, "get_backend", lambda *a, **k: _BowBackend())

    # 1) Ingesta (sin red): un registro por paso; inyectamos la imagen dummy al paso 1.
    records = ingest.build_records([sample_guide], download_images=False)
    assert len(records) == 2
    records[0]["image"] = dummy_image

    # 2) Indexación en Chroma real.
    index.build_index(records, collection=collection)
    # 2 textos + 1 imagen (sólo el paso 1 tiene foto)
    assert collection.count() == 3

    # 3) Recuperación cross-modal por texto.
    hits = retrieve.retrieve(collection=collection, query_text="battery tab", k=3)
    assert hits, "la recuperación no devolvió resultados"
    assert hits[0].rec_id == "816-1"  # el paso de la batería queda primero

    # 4) Generación con backend mockeado: verifica que el contexto citado llega al modelo.
    class _FakeGen(generate.GenerationBackend):
        name = "fake"
        seen = {}

        def complete(self, prompt, image_path=None):
            _FakeGen.seen["prompt"] = prompt
            _FakeGen.seen["image"] = image_path
            return "1. Tira de la pestaña. [G · paso 1]"

    out = generate.answer("¿Cómo saco la batería?", hits, image_path=dummy_image,
                          backend=_FakeGen())
    assert "[G · paso 1]" in out
    assert "battery" in _FakeGen.seen["prompt"].lower()
    assert _FakeGen.seen["image"] == dummy_image
