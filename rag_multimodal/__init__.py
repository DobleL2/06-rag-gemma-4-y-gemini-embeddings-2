"""Paquete demo del RAG multimodal de reparación.

Pipeline pedagógico: ingesta (MyFixit) -> indexación multimodal (Gemini Embedding /
CLIP) -> recuperación cross-modal -> generación citada (Gemma) -> evaluación.

Los módulos están pensados para importarse desde los notebooks del workshop y para
correrse como CLI (``python -m rag_multimodal.<modulo>``).
"""

__all__ = [
    "config",
    "ingest",
    "embed",
    "index",
    "retrieve",
    "generate",
    "evaluate",
]

__version__ = "0.1.0"
