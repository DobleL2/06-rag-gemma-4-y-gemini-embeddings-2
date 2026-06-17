"""Fase 2 — Embeddings multimodales (interfaz intercambiable).

El corazón del proyecto: texto e imagen deben caer en el MISMO espacio vectorial,
porque eso es lo que permite buscar un manual a partir de una foto (cross-modal).

Dos backends detrás de una interfaz común (``EmbeddingBackend``):

  * ``clip``   — abierto/local (sentence-transformers, CLIP). Por defecto: sin
                 credenciales ni costo, corre offline. Texto e imagen en un espacio
                 único (512 dims nativas).
  * ``gemini`` — API de Google (opcional). Aísla aquí el identificador de modelo y la
                 firma multimodal, que cambian con frecuencia.

Matryoshka: cualquier backend puede truncar+renormalizar su vector a ``EMBED_DIM``
(p.ej. clip->128/256/512, gemini->768/1536/3072) para demostrar el trade-off
tamaño-vs-calidad. Todos los vectores se devuelven L2-normalizados (cosine-ready).
"""

from __future__ import annotations

import functools
from abc import ABC, abstractmethod
from typing import List

import numpy as np

from . import config


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def matryoshka(vec: List[float] | np.ndarray, dim: int | None) -> List[float]:
    """Trunca a ``dim`` dimensiones y renormaliza (técnica Matryoshka).

    ``dim=None`` deja el vector nativo. Si ``dim`` supera la dimensión nativa se
    ignora (no se puede 'inventar' dimensiones).
    """
    arr = np.asarray(vec, dtype=np.float32)
    if dim is not None and dim < arr.shape[-1]:
        arr = arr[:dim]
    return _l2_normalize(arr).astype(np.float32).tolist()


# --------------------------------------------------------------------------- #
# Interfaz
# --------------------------------------------------------------------------- #
class EmbeddingBackend(ABC):
    name: str

    @property
    @abstractmethod
    def native_dim(self) -> int: ...

    @abstractmethod
    def _raw_text(self, text: str) -> np.ndarray: ...

    @abstractmethod
    def _raw_image(self, image_path: str) -> np.ndarray: ...

    @property
    def dim(self) -> int:
        d = config.EMBED_DIM
        return min(d, self.native_dim) if d else self.native_dim

    def embed_text(self, text: str, *, is_query: bool = False) -> List[float]:
        return matryoshka(self._raw_text(text), config.EMBED_DIM)

    def embed_image(self, image_path: str) -> List[float]:
        return matryoshka(self._raw_image(image_path), config.EMBED_DIM)


# --------------------------------------------------------------------------- #
# Backend abierto: CLIP vía sentence-transformers
# --------------------------------------------------------------------------- #
class ClipBackend(EmbeddingBackend):
    name = "clip"

    def __init__(self, model_name: str | None = None):
        from sentence_transformers import SentenceTransformer  # import perezoso

        self.model_name = model_name or config.CLIP_MODEL
        self._model = SentenceTransformer(self.model_name)
        # CLIP del SBERT codifica texto y PIL.Image en el mismo espacio.
        self._native = self._model.get_sentence_embedding_dimension() or 512

    @property
    def native_dim(self) -> int:
        return self._native

    def _raw_text(self, text: str) -> np.ndarray:
        return self._model.encode(text or " ", convert_to_numpy=True)

    def _raw_image(self, image_path: str) -> np.ndarray:
        from PIL import Image

        img = Image.open(image_path).convert("RGB")
        return self._model.encode(img, convert_to_numpy=True)


# --------------------------------------------------------------------------- #
# Backend Google: Gemini Embedding (opcional)
# --------------------------------------------------------------------------- #
class GeminiBackend(EmbeddingBackend):
    """Embeddings de Gemini. Requiere GEMINI_API_KEY.

    OJO: el identificador (config.GEMINI_EMBED_MODEL) y el soporte multimodal real
    cambian; confirmá la doc oficial. Si la variante multimodal no está disponible,
    el embedding de imagen puede no caer en el mismo espacio que el texto.
    """

    name = "gemini"

    def __init__(self, model_name: str | None = None):
        from google import genai  # import perezoso

        self.model_name = model_name or config.GEMINI_EMBED_MODEL
        self._client = genai.Client()
        self._native = 3072  # dimensión por defecto de Gemini Embedding

    @property
    def native_dim(self) -> int:
        return self._native

    def _embed(self, contents, task_type: str | None):
        from google.genai import types

        cfg_kwargs = {}
        if config.EMBED_DIM:
            cfg_kwargs["output_dimensionality"] = config.EMBED_DIM
        if task_type:
            cfg_kwargs["task_type"] = task_type
        r = self._client.models.embed_content(
            model=self.model_name,
            contents=contents,
            config=types.EmbedContentConfig(**cfg_kwargs) if cfg_kwargs else None,
        )
        return np.asarray(r.embeddings[0].values, dtype=np.float32)

    def _raw_text(self, text: str) -> np.ndarray:
        return self._embed(text or " ", task_type="RETRIEVAL_DOCUMENT")

    def embed_text(self, text: str, *, is_query: bool = False) -> List[float]:
        task = "RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT"
        return matryoshka(self._embed(text or " ", task_type=task), config.EMBED_DIM)

    def _raw_image(self, image_path: str) -> np.ndarray:
        from google.genai import types

        data = open(image_path, "rb").read()
        part = types.Part.from_bytes(data=data, mime_type="image/jpeg")
        return self._embed(part, task_type=None)


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #
_BACKENDS = {"clip": ClipBackend, "gemini": GeminiBackend}


@functools.lru_cache(maxsize=None)
def get_backend(name: str | None = None) -> EmbeddingBackend:
    """Devuelve (cacheada) la instancia del backend configurado."""
    name = (name or config.EMBED_BACKEND).lower()
    if name not in _BACKENDS:
        raise ValueError(f"backend de embeddings desconocido: {name!r}")
    return _BACKENDS[name]()


# Conveniencias de módulo --------------------------------------------------- #
def embed_text(text: str, *, is_query: bool = False) -> List[float]:
    return get_backend().embed_text(text, is_query=is_query)


def embed_image(image_path: str) -> List[float]:
    return get_backend().embed_image(image_path)
