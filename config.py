"""Configuración central del RAG multimodal de reparación.

TODOS los strings volátiles (identificadores de modelo, que cambian con frecuencia)
y las perillas del pipeline viven aquí. Cambiar de backend abierto a Gemini, o de
Ollama a API gestionada, es editar este archivo o las variables de entorno
correspondientes — nada más.

Las variables de entorno (prefijo ``RAG_``) tienen prioridad sobre los valores por
defecto, para poder overridear sin tocar el archivo.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Rutas
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MYFIXIT_DIR = DATA_DIR / "myfixit"
IMAGES_DIR = DATA_DIR / "images"
EVAL_DIR = DATA_DIR / "eval"
OUTPUTS_DIR = ROOT / "outputs"
CHROMA_DIR = OUTPUTS_DIR / "chroma"
REPORTS_DIR = OUTPUTS_DIR / "reports"

# Archivo de registros generado por la ingesta (Fase 1).
RECORDS_PATH = MYFIXIT_DIR / "records.jsonl"


def _load_dotenv(path: Path) -> None:
    """Carga un .env mínimo (sin dependencias). No pisa variables ya definidas."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")


def _env(name: str, default: str) -> str:
    return os.environ.get(f"RAG_{name}", default)


def _env_int(name: str, default):
    raw = os.environ.get(f"RAG_{name}")
    if raw is None or raw == "":
        return default
    return int(raw)


# --------------------------------------------------------------------------- #
# Embeddings  (Fase 2)
# --------------------------------------------------------------------------- #
# "clip"  -> backend abierto/local (por defecto, sin credenciales ni costo).
# "gemini"-> backend de Google (opcional, requiere GEMINI_API_KEY).
EMBED_BACKEND = _env("EMBED_BACKEND", "clip")

# Modelo del backend abierto (sentence-transformers). clip-ViT-B-32 mapea texto e
# imagen al MISMO espacio (512 dims nativas) -> habilita la búsqueda cross-modal.
CLIP_MODEL = _env("CLIP_MODEL", "clip-ViT-B-32")

# Identificador del modelo de embeddings de Gemini. `gemini-embedding-2` es el
# modelo nativamente multimodal (texto+imagen en un mismo espacio), solo por API.
# Alternativa de texto GA: "gemini-embedding-001". Confirmá el string vigente en
# la doc oficial; vive aquí y en embed.py nada más.
GEMINI_EMBED_MODEL = _env("GEMINI_EMBED_MODEL", "gemini-embedding-2")

# Dimensión Matryoshka: truncar+renormalizar el vector a esta cantidad de dims.
# None = usar la dimensión nativa del backend.
#   - backend clip:   nativo 512  -> demo con 128 / 256 / 512
#   - backend gemini: nativo 3072 -> demo con 768 / 1536 / 3072
# Punto didáctico: barrer este valor y registrar tamaño en disco vs. calidad.
EMBED_DIM = _env_int("EMBED_DIM", None)

# --------------------------------------------------------------------------- #
# Vector store  (Fase 2 / 3)
# --------------------------------------------------------------------------- #
COLLECTION_NAME = _env("COLLECTION_NAME", "manuales")
TOP_K = _env_int("TOP_K", 5)

# --------------------------------------------------------------------------- #
# Generación  (Fase 4)
# --------------------------------------------------------------------------- #
# "ollama" -> Gemma local (por defecto). "gemini" -> API gestionada.
GEN_BACKEND = _env("GEN_BACKEND", "ollama")

# Etiqueta de Gemma en Ollama. Default: gemma4:e2b (el más liviano de Gemma 4, ~7 GB).
# Más calidad con gemma4:e4b o gemma4:12b si el hardware lo permite. Los outputs de
# los notebooks se generaron con gemma4:12b. Confirmá la etiqueta con `ollama list`.
GEMMA_MODEL = _env("GEMMA_MODEL", "gemma4:e2b")

# Modelo generativo de Gemini cuando GEN_BACKEND="gemini".
GEMINI_GEN_MODEL = _env("GEMINI_GEN_MODEL", "gemini-2.5-flash")

# Límite opcional de tokens de salida de Gemma (Ollama). Acelera modelos grandes en
# hardware modesto sin cambiar el contenido, sólo el largo. None/0 = sin límite.
GEN_NUM_PREDICT = _env_int("GEN_NUM_PREDICT", None)

# Gemma 4 es un modelo de razonamiento ("thinking"): piensa antes de responder. Para
# respuestas citadas de manual eso es lento e innecesario. Por defecto lo desactivamos
# (think=False) → más rápido y va directo al contenido. RAG_GEN_THINK=1 lo reactiva.
GEN_THINK = bool(_env_int("GEN_THINK", 0))

# --------------------------------------------------------------------------- #
# Ingesta  (Fase 1)
# --------------------------------------------------------------------------- #
# Categoría de MyFixit a usar. "Mac" es la única con anotaciones humanas -> verdad
# de referencia barata. Acotar el tamaño con INGEST_LIMIT para iterar rápido.
INGEST_CATEGORY = _env("INGEST_CATEGORY", "Mac")
INGEST_LIMIT = _env_int("INGEST_LIMIT", 30)
# Máx. de guías por dispositivo (campo Category). El corpus viene ordenado por
# dispositivo; sin tope, las primeras N guías caen en 1-2 equipos con pasos de texto
# idénticos -> evaluación distorsionada. None = sin tope. 1 = una guía por dispositivo.
INGEST_MAX_PER_DEVICE = _env_int("INGEST_MAX_PER_DEVICE", None)


def ensure_dirs() -> None:
    """Crea las carpetas de datos/salida si no existen (idempotente)."""
    for d in (MYFIXIT_DIR, IMAGES_DIR, EVAL_DIR, CHROMA_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
