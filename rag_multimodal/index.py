"""Fase 2 — Indexación: embeddings -> base vectorial (Chroma).

Por cada registro generamos hasta dos vectores en la MISMA colección:
  * uno de texto  (id ``<rec_id>-t``, modality="text")
  * uno de imagen (id ``<rec_id>-i``, modality="image")  -> sólo si el paso tiene foto

Que texto e imagen convivan en una colección única es lo que habilita la búsqueda
cross-modal (una foto recupera el paso de texto, y viceversa).

Uso:
    python -m rag_multimodal.index                  # indexa data/myfixit/records.jsonl
    python -m rag_multimodal.index --reset --dim 256
"""

from __future__ import annotations

import argparse
from typing import Iterable

try:
    from tqdm import tqdm
except ImportError:  # tqdm es opcional: degradar a identidad
    def tqdm(it, **kwargs):
        return it

from . import config, embed
from .ingest import load_records

# Metadatos que sí son escalares (Chroma no acepta None ni listas).
_SCALAR_KEYS = ("guidid", "guide", "category", "step", "url")


def get_collection(persist: str | None = None, name: str | None = None, reset: bool = False):
    """Abre (o crea) la colección Chroma persistida, con distancia coseno."""
    import chromadb

    persist = str(persist or config.CHROMA_DIR)
    name = name or config.COLLECTION_NAME
    client = chromadb.PersistentClient(path=persist)
    if reset:
        try:
            client.delete_collection(name)
        except Exception:
            pass
    return client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})


def _clean_meta(rec: dict, modality: str) -> dict:
    meta = {k: rec.get(k) for k in _SCALAR_KEYS if rec.get(k) is not None}
    meta["rec_id"] = rec["id"]
    meta["modality"] = modality
    # Listas -> string para que Chroma las acepte (útiles como pistas/depuración).
    if rec.get("parts"):
        meta["parts"] = ", ".join(rec["parts"])
    if rec.get("tools"):
        meta["tools"] = ", ".join(rec["tools"])
    return meta


def build_index(
    records: Iterable[dict],
    collection=None,
    backend: embed.EmbeddingBackend | None = None,
    with_images: bool = True,
    batch_size: int = 64,
) -> "object":
    """Embebe los registros y los carga a la colección. Devuelve la colección."""
    col = collection if collection is not None else get_collection()
    be = backend or embed.get_backend()

    ids, embs, docs, metas = [], [], [], []

    def flush():
        if ids:
            col.add(ids=ids, embeddings=embs, documents=docs, metadatas=metas)
            ids.clear(); embs.clear(); docs.clear(); metas.clear()

    records = list(records)
    for rec in tqdm(records, desc=f"indexando ({be.name}, dim={be.dim})"):
        text = rec.get("text") or ""
        ids.append(rec["id"] + "-t")
        embs.append(be.embed_text(text))
        docs.append(text)
        metas.append(_clean_meta(rec, "text"))

        if with_images and rec.get("image"):
            try:
                vec = be.embed_image(rec["image"])
            except Exception as e:
                print(f"[index] aviso: imagen {rec['image']} falló: {e}")
            else:
                ids.append(rec["id"] + "-i")
                embs.append(vec)
                docs.append(text)  # el documento sigue siendo el texto del paso
                metas.append(_clean_meta(rec, "image"))

        if len(ids) >= batch_size:
            flush()
    flush()
    return col


def derive_collection_at_dim(
    source=None,
    dim: int = None,
    target_name: str = None,
    ephemeral: bool = True,
):
    """Crea una colección a una dimensión MENOR truncando los vectores ya indexados.

    Aprovecha Matryoshka: en vez de re-llamar a la API de embeddings para cada
    dimensión del barrido, lee los vectores de ``source`` (típicamente indexados a la
    dim nativa, p.ej. 3072) y los trunca+renormaliza con ``embed.matryoshka`` — **cero
    requests adicionales**. Devuelve la nueva colección.

    - ``ephemeral=True`` la crea en memoria (no toca disco), ideal para el barrido del
      notebook 02 y el ablation del 05.
    """
    import chromadb

    src = source if source is not None else get_collection()
    got = src.get(include=["embeddings", "documents", "metadatas"])
    ids = got["ids"]
    embs = got["embeddings"]
    docs = got.get("documents") or [None] * len(ids)
    metas = got.get("metadatas") or [{}] * len(ids)

    truncated = [embed.matryoshka(e, dim) for e in embs]

    if ephemeral:
        client = chromadb.EphemeralClient()
    else:
        client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    name = target_name or f"{src.name}_dim{dim}"
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})
    # Carga por lotes para no exceder límites de Chroma.
    for i in range(0, len(ids), 256):
        sl = slice(i, i + 256)
        col.add(ids=ids[sl], embeddings=truncated[sl],
                documents=docs[sl], metadatas=metas[sl])
    return col


def collection_dim(collection=None) -> int:
    """Dimensión efectiva de los vectores guardados en la colección (mide 1 vector)."""
    col = collection if collection is not None else get_collection()
    got = col.get(limit=1, include=["embeddings"])
    embs = got.get("embeddings")
    if embs is not None and len(embs) > 0:
        return len(embs[0])
    return 0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Indexa records.jsonl en Chroma")
    ap.add_argument("--reset", action="store_true", help="recrear la colección")
    ap.add_argument("--no-images", action="store_true", help="indexar sólo texto")
    ap.add_argument("--dim", type=int, default=None, help="override de EMBED_DIM (Matryoshka)")
    args = ap.parse_args(argv)
    if args.dim is not None:
        config.EMBED_DIM = args.dim  # override en caliente para el barrido Matryoshka
        embed.get_backend.cache_clear()

    records = load_records()
    col = get_collection(reset=args.reset)
    build_index(records, collection=col, with_images=not args.no_images)
    print(f"[index] colección '{col.name}' con {col.count()} vectores "
          f"(backend={config.EMBED_BACKEND}, dim={embed.get_backend().dim})")


if __name__ == "__main__":
    main()
