"""Fase 1 — Ingesta y preprocesamiento de MyFixit.

Descarga (o lee local) el corpus de manuales de iFixit, lo recorta a un subconjunto
manejable, descarga las imágenes de cada paso y construye ``records.jsonl``: un
registro indexable por paso (= un fragmento recuperable con su texto y su imagen).

Esquema real de MyFixit (confirmado contra el repo rub-ksv/MyFixit-Dataset):

    {"Title": str, "Guidid": int, "Category": <modelo específico>,
     "Ancestors": ["MacBook", "Mac Laptop", "Mac", "Root"],   # categoría amplia aquí
     "Url": str, "Toolbox": [{"Name": str|list, ...}],
     "Steps": [{"Order": int, "Text_raw": str,
                "Lines": [{"Text": str}], "Images": [url, ...],
                "Word_level_parts_clean": [str], ...}]}

Nota: la propuesta filtraba por ``Category.startswith("Mac")``, pero ``Category`` es
el modelo específico (p.ej. "PowerBook G3 Wallstreet"); la categoría amplia está en
``Ancestors``. Por eso filtramos contra ``Ancestors``.

Uso:
    python -m rag_multimodal.ingest                 # usa config (Mac, 30 guías)
    python -m rag_multimodal.ingest --limit 50 --category Mac --no-images
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Iterable, Iterator

from . import config

# URL del corpus por categoría. Override con RAG_MYFIXIT_URL si cambia el repo.
DATASET_URL_TMPL = os.environ.get(
    "RAG_MYFIXIT_URL",
    "https://raw.githubusercontent.com/rub-ksv/MyFixit-Dataset/master/jsons/{file}.json",
)


# --------------------------------------------------------------------------- #
# Descarga del corpus
# --------------------------------------------------------------------------- #
def dataset_file(category: str = None) -> Path:
    """Ruta local del JSON del corpus para una categoría (p.ej. data/myfixit/Mac.json)."""
    category = category or config.INGEST_CATEGORY
    # El nombre de archivo del repo es la categoría amplia (Mac, Phone, ...).
    fname = category.split()[0].capitalize()
    return config.MYFIXIT_DIR / f"{fname}.json"


def download_dataset(category: str = None, force: bool = False) -> Path:
    """Descarga el JSON del corpus si no está cacheado. Devuelve la ruta local."""
    import requests  # import perezoso: los tests no necesitan red

    config.ensure_dirs()
    dest = dataset_file(category)
    if dest.exists() and not force:
        return dest
    fname = dest.stem
    url = DATASET_URL_TMPL.format(file=fname)
    print(f"[ingest] descargando corpus {fname} desde {url} ...")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dest, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
    print(f"[ingest] guardado en {dest} ({dest.stat().st_size/1e6:.1f} MB)")
    return dest


# --------------------------------------------------------------------------- #
# Parseo
# --------------------------------------------------------------------------- #
def iter_guides(
    path: Path,
    category: str = None,
    limit: int = None,
    max_per_device: int = None,
) -> Iterator[dict]:
    """Itera guías (una por línea) filtrando por categoría amplia (Ancestors).

    ``max_per_device`` limita cuántas guías se toman por dispositivo (campo
    ``Category``, el modelo específico). El archivo viene ordenado por dispositivo,
    así que sin este tope las primeras N guías caen casi todas en el mismo equipo y
    comparten pasos con texto idéntico — lo que distorsiona la evaluación. Con el
    tope, el muestreo abarca dispositivos variados.
    """
    from collections import Counter

    category = category or config.INGEST_CATEGORY
    n = 0
    per_device: Counter = Counter()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                g = json.loads(line)
            except json.JSONDecodeError:
                continue
            if category:
                ancestors = g.get("Ancestors") or []
                if ancestors:
                    if category not in ancestors:
                        continue
                # Fallback sólo si no hay Ancestors (datos atípicos).
                elif not g.get("Category", "").startswith(category):
                    continue
            if max_per_device:
                dev = g.get("Category", "")
                if per_device[dev] >= max_per_device:
                    continue
                per_device[dev] += 1
            yield g
            n += 1
            if limit and n >= limit:
                return


def step_text(step: dict) -> str:
    """Texto del paso: prioriza Text_raw; cae a unir las Lines."""
    raw = step.get("Text_raw")
    if raw:
        return raw.strip()
    lines = step.get("Lines") or []
    parts = []
    for ln in lines:
        if isinstance(ln, dict):
            parts.append(ln.get("Text", ""))
        elif isinstance(ln, str):
            parts.append(ln)
    return " ".join(p for p in parts if p).strip()


def step_parts(step: dict) -> list[str]:
    """Partes desensambladas anotadas (sólo categoría Mac). Útil como verdad de ref."""
    parts = step.get("Word_level_parts_clean")
    if isinstance(parts, list):
        return [p for p in parts if isinstance(p, str)]
    return []


def _toolbox_names(guide: dict) -> list[str]:
    names = []
    for t in guide.get("Toolbox") or []:
        name = t.get("Name") if isinstance(t, dict) else None
        if isinstance(name, list):
            names.extend(name)
        elif isinstance(name, str):
            names.append(name)
    return names


# --------------------------------------------------------------------------- #
# Imágenes
# --------------------------------------------------------------------------- #
def download_image(url: str, dest: Path, timeout: int = 30) -> bool:
    """Descarga una imagen a ``dest`` si no existe. Devuelve True si quedó en disco."""
    import requests  # import perezoso

    if dest.exists() and dest.stat().st_size > 0:
        return True
    try:
        r = requests.get(url, timeout=timeout)
        if r.ok and r.content:
            dest.write_bytes(r.content)
            return True
    except Exception as e:  # red caída / enlace muerto: saltar el paso
        print(f"[ingest] aviso: no se pudo descargar {url}: {e}")
    return False


# --------------------------------------------------------------------------- #
# Construcción de registros
# --------------------------------------------------------------------------- #
def build_records(
    guides: Iterable[dict],
    img_dir: Path = None,
    download_images: bool = True,
) -> list[dict]:
    """Convierte guías en registros (1 paso = 1 registro)."""
    img_dir = Path(img_dir or config.IMAGES_DIR)
    img_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    for g in guides:
        gid = g.get("Guidid")
        tools = _toolbox_names(g)
        for step in g.get("Steps") or []:
            order = step.get("Order")
            text = step_text(step)
            image_url = None
            image_path = None
            for url in step.get("Images") or []:
                if not url:
                    continue
                image_url = url
                dest = img_dir / f"{gid}_{order}.jpg"
                if download_images:
                    if download_image(url, dest):
                        image_path = str(dest)
                else:
                    image_path = str(dest) if dest.exists() else None
                break  # una imagen por paso para empezar (decisión de chunking)

            records.append(
                {
                    "id": f"{gid}-{order}",
                    "guidid": gid,
                    "guide": g.get("Title"),
                    "category": g.get("Category"),
                    "step": order,
                    "text": text,
                    "image": image_path,
                    "image_url": image_url,
                    "url": g.get("Url"),
                    "parts": step_parts(step),
                    "tools": tools,
                }
            )
    return records


def write_records(records: list[dict], path: Path = None) -> Path:
    path = Path(path or config.RECORDS_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return path


def load_records(path: Path = None) -> list[dict]:
    """Carga records.jsonl producido por la ingesta."""
    path = Path(path or config.RECORDS_PATH)
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def run(
    category: str = None,
    limit: int = None,
    download_images: bool = True,
    force_download: bool = False,
    max_per_device: int = None,
) -> Path:
    category = category or config.INGEST_CATEGORY
    limit = config.INGEST_LIMIT if limit is None else limit
    if max_per_device is None:
        max_per_device = config.INGEST_MAX_PER_DEVICE
    path = download_dataset(category, force=force_download)
    guides = list(iter_guides(path, category=category, limit=limit,
                              max_per_device=max_per_device))
    n_dev = len({g.get("Category") for g in guides})
    print(f"[ingest] {len(guides)} guías de '{category}' ({n_dev} dispositivos, "
          f"límite {limit}, máx/dispositivo {max_per_device})")
    records = build_records(guides, download_images=download_images)
    out = write_records(records)
    with_img = sum(1 for r in records if r["image"])
    print(f"[ingest] {len(records)} registros ({with_img} con imagen) -> {out}")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Ingesta de MyFixit -> records.jsonl")
    ap.add_argument("--category", default=None, help="categoría amplia (default: config)")
    ap.add_argument("--limit", type=int, default=None, help="máx. de guías")
    ap.add_argument("--max-per-device", type=int, default=None,
                    help="máx. de guías por dispositivo (variedad; default: config)")
    ap.add_argument("--no-images", action="store_true", help="no descargar imágenes")
    ap.add_argument("--force", action="store_true", help="re-descargar el corpus")
    args = ap.parse_args(argv)
    run(
        category=args.category,
        limit=args.limit,
        download_images=not args.no_images,
        force_download=args.force,
        max_per_device=args.max_per_device,
    )


if __name__ == "__main__":
    main()
