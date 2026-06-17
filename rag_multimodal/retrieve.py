"""Fase 3 — Recuperación cross-modal.

Embebe la consulta (una foto, un texto, o ambos) con el MISMO modelo del índice y
trae los ``k`` vecinos más cercanos de la base vectorial. El caso estrella: una foto
de una pieza recupera el paso de manual correcto.

Uso:
    python -m rag_multimodal.retrieve --text "como retiro la bateria"
    python -m rag_multimodal.retrieve --image data/images/816_1.jpg --k 5
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from . import config, embed
from .index import get_collection


@dataclass
class Hit:
    rec_id: str
    text: str
    metadata: dict
    distance: float

    @property
    def guide(self) -> str:
        return self.metadata.get("guide", "?")

    @property
    def step(self):
        return self.metadata.get("step", "?")


def _query_vector(image_path: Optional[str], query_text: Optional[str]) -> List[float]:
    """Vector de consulta. Si hay foto y texto, promedia ambos (fusión simple)."""
    be = embed.get_backend()
    vecs = []
    if image_path:
        vecs.append(np.asarray(be.embed_image(image_path), dtype=np.float32))
    if query_text:
        vecs.append(np.asarray(be.embed_text(query_text, is_query=True), dtype=np.float32))
    if not vecs:
        raise ValueError("retrieve necesita al menos image_path o query_text")
    v = np.mean(vecs, axis=0)
    norm = np.linalg.norm(v)
    return (v / norm if norm > 0 else v).tolist()


def retrieve(
    collection=None,
    image_path: Optional[str] = None,
    query_text: Optional[str] = None,
    k: int = None,
    dedup_by_guide: bool = False,
) -> List[Hit]:
    """Devuelve los ``k`` pasos/guías más cercanos a la consulta."""
    col = collection if collection is not None else get_collection()
    k = config.TOP_K if k is None else k
    qvec = _query_vector(image_path, query_text)

    # Pedimos de más si vamos a deduplicar por guía.
    n = k * 4 if dedup_by_guide else k
    res = col.query(query_embeddings=[qvec], n_results=n)

    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]

    hits: List[Hit] = []
    seen_guides = set()
    for doc, meta, dist in zip(docs, metas, dists):
        if dedup_by_guide:
            g = meta.get("guidid")
            if g in seen_guides:
                continue
            seen_guides.add(g)
        hits.append(Hit(meta.get("rec_id", ""), doc, meta, dist))
        if len(hits) >= k:
            break
    return hits


def format_hits(hits: List[Hit]) -> str:
    lines = []
    for i, h in enumerate(hits, 1):
        mod = h.metadata.get("modality", "?")
        snippet = (h.text or "").replace("\n", " ")[:90]
        lines.append(f"{i:>2}. [{h.guide} · paso {h.step} · {mod}] "
                     f"dist={h.distance:.3f}  {snippet}")
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Recuperación cross-modal")
    ap.add_argument("--image", default=None, help="ruta de la foto de consulta")
    ap.add_argument("--text", default=None, help="consulta de texto")
    ap.add_argument("--k", type=int, default=None, help="top-k (default: config.TOP_K)")
    ap.add_argument("--dedup", action="store_true", help="deduplicar por guía")
    args = ap.parse_args(argv)

    hits = retrieve(image_path=args.image, query_text=args.text, k=args.k,
                    dedup_by_guide=args.dedup)
    print(format_hits(hits))


if __name__ == "__main__":
    main()
