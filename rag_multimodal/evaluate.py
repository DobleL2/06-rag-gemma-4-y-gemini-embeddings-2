"""Fase 5 — Evaluación en dos planos.

Plano 1 — Recuperación cross-modal en MyFixit (auto-supervisado):
    La FOTO de un paso es la consulta; su paso de TEXTO es el objetivo correcto.
    Para evitar el match trivial, la consulta-imagen se busca SÓLO contra vectores
    de TEXTO (modality="text"); la imagen no está en ese subíndice. Métricas:
    Recall@1/5/10 y MRR.

Plano 2 — End-to-end en MP-DocVQA (estándar):
    Se indexan páginas (imágenes) de PDFs, se recupera top-k por pregunta, se genera
    con Gemma y se mide ANLS contra la respuesta de referencia + Recall@k contra la
    página de evidencia. ANLS es la métrica oficial del benchmark.

Uso:
    python -m rag_multimodal.evaluate --plano myfixit --top-k 10
    python -m rag_multimodal.evaluate --plano docvqa --questions data/eval/docvqa.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List, Optional

from . import config, embed
from .index import get_collection


# --------------------------------------------------------------------------- #
# Métricas de texto (ANLS)
# --------------------------------------------------------------------------- #
def levenshtein(a: str, b: str) -> int:
    """Distancia de edición clásica (programación dinámica)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def normalized_levenshtein(a: str, b: str) -> float:
    a = (a or "").strip().lower()
    b = (b or "").strip().lower()
    if not a and not b:
        return 0.0
    return levenshtein(a, b) / max(len(a), len(b))


def anls_score(pred: str, golds: List[str], threshold: float = 0.5) -> float:
    """ANLS de una predicción contra una o más respuestas de referencia.

    Toma el mejor (mínimo) NLS sobre las referencias; si supera el umbral de
    distancia (1 - NLS < threshold) se descarta a 0 (criterio oficial DocVQA).
    """
    if not golds:
        return 0.0
    best = 0.0
    for g in golds:
        nls = normalized_levenshtein(pred, g)
        score = 1.0 - nls
        if nls > (1.0 - threshold):  # equivalente a score < threshold
            score = 0.0
        best = max(best, score)
    return best


# --------------------------------------------------------------------------- #
# Plano 1 — Recall@k / MRR en MyFixit
# --------------------------------------------------------------------------- #
def _indexed_image_vector(col, rec_id: str):
    """Devuelve el embedding de imagen YA almacenado en el índice (id ``<rec_id>-i``).

    Reutilizar el vector indexado evita re-llamar a la API de embeddings durante la
    evaluación (importante con cuotas de free tier) y mide exactamente lo que está
    en el índice. Devuelve None si ese registro no tiene vector-imagen.
    """
    got = col.get(ids=[f"{rec_id}-i"], include=["embeddings"])
    embs = got.get("embeddings")
    if embs is not None and len(embs) > 0:
        return embs[0]
    return None


def _query_text_only(col, k: int, image_path: str = None, query_vector=None) -> List[str]:
    """Recupera rec_ids de vectores de TEXTO usando una foto como consulta.

    Pasá ``query_vector`` (embedding ya calculado/indexado) para no llamar a la API;
    si no, se embebe ``image_path`` en caliente.
    """
    qvec = query_vector if query_vector is not None else embed.get_backend().embed_image(image_path)
    res = col.query(
        query_embeddings=[qvec],
        n_results=k,
        where={"modality": "text"},  # excluye vectores-imagen -> sin match trivial
    )
    return [m.get("rec_id") for m in res["metadatas"][0]]


def recall_mrr_myfixit(
    records: List[dict],
    collection=None,
    ks: tuple = (1, 5, 10),
    limit: Optional[int] = None,
    use_indexed_vectors: bool = True,
) -> dict:
    """Recall@k / MRR cross-modal (foto→texto) en MyFixit.

    ``use_indexed_vectors=True`` (default) reutiliza los embeddings de imagen ya
    guardados en el índice → sin llamadas a la API. Si un registro no tiene vector
    indexado, cae a embeber la imagen en caliente.
    """
    maxk = max(ks)
    holdout = [r for r in records if r.get("image")]
    if limit:
        holdout = holdout[:limit]
    if not holdout:
        raise ValueError("no hay registros con imagen para evaluar el Plano 1")
    col = collection if collection is not None else get_collection()

    hits_at = {k: 0 for k in ks}
    rr_sum = 0.0
    evaluated = 0
    for rec in holdout:
        qvec = _indexed_image_vector(col, rec["id"]) if use_indexed_vectors else None
        if qvec is not None:
            ranked = _query_text_only(col, maxk, query_vector=qvec)
        else:
            ranked = _query_text_only(col, maxk, image_path=rec["image"])
        evaluated += 1
        rank = ranked.index(rec["id"]) + 1 if rec["id"] in ranked else None
        for k in ks:
            if rank and rank <= k:
                hits_at[k] += 1
        rr_sum += (1.0 / rank) if rank else 0.0

    n = evaluated
    return {
        "plano": "myfixit",
        "n": n,
        "backend": config.EMBED_BACKEND,
        "dim": embed.get_backend().dim,
        **{f"recall@{k}": round(hits_at[k] / n, 4) for k in ks},
        "mrr": round(rr_sum / n, 4),
    }


# --------------------------------------------------------------------------- #
# Plano 2 — End-to-end en MP-DocVQA
# --------------------------------------------------------------------------- #
def load_docvqa(questions_path: Path) -> List[dict]:
    """Lee preguntas en JSONL: {question, answers:[...], pages:[img...], evidence_page}."""
    with open(questions_path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def _index_pages(pages: List[str], collection, backend) -> None:
    """Indexa páginas-imagen efímeras (id = ruta) en la colección."""
    ids, embs, metas, docs = [], [], [], []
    for p in pages:
        ids.append(p)
        embs.append(backend.embed_image(p))
        metas.append({"page": p, "modality": "page"})
        docs.append(p)
    if ids:
        collection.add(ids=ids, embeddings=embs, metadatas=metas, documents=docs)


def evaluate_docvqa(
    questions_path: Path,
    ks: tuple = (1, 5),
    generate: bool = True,
    limit: Optional[int] = None,
) -> dict:
    """Indexa páginas, recupera, genera con Gemma y mide ANLS + Recall@k."""
    import chromadb

    from .generate import answer
    from .retrieve import Hit

    qs = load_docvqa(questions_path)
    if limit:
        qs = qs[:limit]
    be = embed.get_backend()
    maxk = max(ks)

    anls_sum = 0.0
    hits_at = {k: 0 for k in ks}
    t0 = time.time()

    for item in qs:
        # Colección efímera en memoria por documento (páginas propias de la pregunta).
        client = chromadb.EphemeralClient()
        col = client.get_or_create_collection("doc", metadata={"hnsw:space": "cosine"})
        _index_pages(item["pages"], col, be)

        qvec = be.embed_text(item["question"], is_query=True)
        res = col.query(query_embeddings=[qvec], n_results=min(maxk, len(item["pages"])))
        ranked_pages = res["ids"][0]

        # Recall@k contra la página de evidencia.
        ev = item.get("evidence_page")
        if ev is not None:
            for k in ks:
                if ev in ranked_pages[:k]:
                    hits_at[k] += 1

        # ANLS de la respuesta generada con las páginas top-k como contexto.
        if generate:
            top = ranked_pages[: ks[0] if ks else 1]
            hits = [Hit(p, f"(página {p})", {"guide": Path(p).stem, "step": "-"}, 0.0)
                    for p in top]
            pred = answer(item["question"], hits, image_path=top[0] if top else None)
        else:
            pred = ""
        anls_sum += anls_score(pred, item.get("answers", []))

    n = len(qs)
    return {
        "plano": "docvqa",
        "n": n,
        "backend": config.EMBED_BACKEND,
        "gen_backend": config.GEN_BACKEND if generate else None,
        "anls": round(anls_sum / n, 4) if n else 0.0,
        **{f"recall@{k}": round(hits_at[k] / n, 4) for k in ks},
        "seconds": round(time.time() - t0, 1),
    }


# --------------------------------------------------------------------------- #
# Reportes
# --------------------------------------------------------------------------- #
def write_report(metrics: dict, name: str = None) -> Path:
    config.ensure_dirs()
    name = name or f"eval_{metrics.get('plano','x')}_{int(time.time())}"
    path = config.REPORTS_DIR / f"{name}.json"
    path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eval] reporte -> {path}")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Evaluación del RAG multimodal")
    ap.add_argument("--plano", choices=["myfixit", "docvqa"], default="myfixit")
    ap.add_argument("--top-k", type=int, default=10, help="k máximo de Recall@k")
    ap.add_argument("--limit", type=int, default=None, help="máx. de consultas")
    ap.add_argument("--questions", default=str(config.EVAL_DIR / "docvqa.jsonl"))
    ap.add_argument("--no-generate", action="store_true",
                    help="docvqa: sólo recuperación, sin llamar a Gemma")
    args = ap.parse_args(argv)

    if args.plano == "myfixit":
        from .ingest import load_records
        ks = tuple(k for k in (1, 5, 10) if k <= args.top_k) or (args.top_k,)
        metrics = recall_mrr_myfixit(load_records(), ks=ks, limit=args.limit)
    else:
        qpath = Path(args.questions)
        if not qpath.exists():
            raise SystemExit(
                f"No existe {qpath}. MP-DocVQA requiere descarga/registro; coloca un "
                "JSONL con {question, answers, pages:[img...], evidence_page} ahí. "
                "Ver notebooks/06_evaluacion_mpdocvqa_anls.ipynb."
            )
        ks = tuple(k for k in (1, 5) if k <= args.top_k) or (args.top_k,)
        metrics = evaluate_docvqa(qpath, ks=ks, generate=not args.no_generate,
                                  limit=args.limit)

    write_report(metrics)


if __name__ == "__main__":
    main()
