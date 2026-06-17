"""Fase 4 — Generación citada con Gemma (interfaz intercambiable).

Construye el prompt con los fragmentos recuperados y pide una respuesta
*fundamentada y citada*: el modelo debe responder SOLO con el contexto y citar
``[Guía · paso N]`` para que cada afirmación sea rastreable al manual.

Dos backends detrás de ``GenerationBackend``:
  * ``ollama`` — Gemma local (por defecto). Privado, offline, sin costo.
  * ``gemini`` — API gestionada (opcional).

Uso:
    python -m rag_multimodal.generate --text "como retiro la bateria"
    python -m rag_multimodal.generate --image data/images/816_1.jpg --q "que hago aqui?"
"""

from __future__ import annotations

import argparse
from abc import ABC, abstractmethod
from typing import List, Optional

from . import config
from .retrieve import Hit, retrieve

PROMPT = """Eres un asistente de reparación. Responde SOLO con la información del
contexto. Si el contexto no alcanza, dilo explícitamente. Cita la guía y el paso
entre corchetes después de cada instrucción.

Pregunta: {q}

Contexto recuperado:
{ctx}

Respuesta (pasos numerados, cada uno con su cita [Guía · paso N]):"""

NO_CONTEXT_PROMPT = """Eres un asistente de reparación. Responde la siguiente
pregunta lo mejor que puedas.

Pregunta: {q}

Respuesta:"""


def build_context(hits: List[Hit]) -> str:
    return "\n\n".join(
        f"[{h.guide} · paso {h.step}] {h.text}" for h in hits if h.text
    )


# --------------------------------------------------------------------------- #
# Interfaz
# --------------------------------------------------------------------------- #
class GenerationBackend(ABC):
    name: str

    @abstractmethod
    def complete(self, prompt: str, image_path: Optional[str] = None) -> str: ...


class OllamaBackend(GenerationBackend):
    name = "ollama"

    def __init__(self, model: str | None = None):
        self.model = model or config.GEMMA_MODEL

    def complete(self, prompt: str, image_path: Optional[str] = None) -> str:
        import ollama  # import perezoso

        msg = {"role": "user", "content": prompt}
        if image_path:
            msg["images"] = [image_path]  # Gemma acepta imagen de entrada
        options = {}
        # Límite opcional de tokens de salida (None/0 = sin límite).
        if config.GEN_NUM_PREDICT:
            options["num_predict"] = config.GEN_NUM_PREDICT
        kwargs = {"options": options or None}
        # Gemma 4 es un modelo de razonamiento: por defecto "piensa" antes de
        # responder, lo que es lento y, para respuestas citadas de manual, innecesario.
        # think=False lo desactiva (más rápido y va directo al content). Algunos
        # modelos/runtimes no aceptan el flag → se reintenta sin él.
        if not config.GEN_THINK:
            kwargs["think"] = False
        try:
            resp = ollama.chat(model=self.model, messages=[msg], **kwargs)
        except Exception:
            # Si el modelo/runtime no soporta el flag think, reintentar sin él.
            if "think" in kwargs:
                kwargs.pop("think")
                resp = ollama.chat(model=self.model, messages=[msg], **kwargs)
            else:
                raise
        return resp["message"]["content"]


class GeminiGenBackend(GenerationBackend):
    name = "gemini"

    def __init__(self, model: str | None = None):
        from google import genai  # import perezoso

        self.model = model or config.GEMINI_GEN_MODEL
        self._client = genai.Client()

    def complete(self, prompt: str, image_path: Optional[str] = None) -> str:
        from google.genai import types

        contents = [prompt]
        if image_path:
            data = open(image_path, "rb").read()
            contents.append(types.Part.from_bytes(data=data, mime_type="image/jpeg"))
        resp = self._client.models.generate_content(model=self.model, contents=contents)
        return resp.text


_BACKENDS = {"ollama": OllamaBackend, "gemini": GeminiGenBackend}


def get_backend(name: str | None = None) -> GenerationBackend:
    name = (name or config.GEN_BACKEND).lower()
    if name not in _BACKENDS:
        raise ValueError(f"backend de generación desconocido: {name!r}")
    return _BACKENDS[name]()


# --------------------------------------------------------------------------- #
# API de alto nivel
# --------------------------------------------------------------------------- #
def answer(
    question: str,
    hits: List[Hit],
    image_path: Optional[str] = None,
    backend: GenerationBackend | None = None,
    use_context: bool = True,
) -> str:
    """Genera la respuesta citada a partir de los fragmentos recuperados.

    ``use_context=False`` produce la respuesta SIN RAG (para el contraste didáctico
    con-vs-sin contexto).
    """
    be = backend or get_backend()
    if use_context:
        prompt = PROMPT.format(q=question, ctx=build_context(hits))
    else:
        prompt = NO_CONTEXT_PROMPT.format(q=question)
    return be.complete(prompt, image_path=image_path)


def ask(
    question: str,
    image_path: Optional[str] = None,
    query_text: Optional[str] = None,
    k: int = None,
    collection=None,
) -> tuple[str, List[Hit]]:
    """Pipeline completo: recupera y luego genera. Devuelve (respuesta, hits)."""
    hits = retrieve(collection=collection, image_path=image_path,
                    query_text=query_text or question, k=k)
    resp = answer(question, hits, image_path=image_path)
    return resp, hits


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Generación citada con Gemma")
    ap.add_argument("--q", "--text", dest="q", default=None, help="pregunta")
    ap.add_argument("--image", default=None, help="foto de consulta (opcional)")
    ap.add_argument("--k", type=int, default=None)
    args = ap.parse_args(argv)
    question = args.q or "¿Cuáles son los pasos para esta reparación?"

    resp, hits = ask(question, image_path=args.image, query_text=args.q, k=args.k)
    print("=== Fragmentos recuperados ===")
    for h in hits:
        print(f"  [{h.guide} · paso {h.step}] dist={h.distance:.3f}")
    print("\n=== Respuesta ===")
    print(resp)


if __name__ == "__main__":
    main()
