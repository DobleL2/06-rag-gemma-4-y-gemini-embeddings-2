# Decisiones de diseño y desviaciones vs. la propuesta

Este documento registra **por qué** la implementación difiere en puntos concretos de
`plan_implementacion_rag_multimodal.md`. La propuesta sigue siendo la referencia conceptual.

## 1. Backends intercambiables (la desviación principal)

La propuesta asume `gemini-embedding-2` multimodal directo y `gemma4` en Ollama. Pero:

- Los **identificadores de modelo cambian** y la multimodalidad real de la API de Google no está
  garantizada (la propuesta misma lo advierte en §3 y §10).
- Un workshop debe **correr sin credenciales ni costo**.

Por eso introdujimos dos abstracciones que **no estaban en la propuesta**:

- `EmbeddingBackend` (`embed.py`): `clip` (abierto, por defecto) | `gemini` (opcional).
- `GenerationBackend` (`generate.py`): `ollama` (por defecto) | `gemini` (opcional).

Todos los strings volátiles viven en `config.py`. Cambiar de backend es editar config/env.

**Consecuencia:** el camino por defecto usa CLIP (512 dims) + Gemma en Ollama. La ruta Gemini queda
lista pero opcional, para cuando se confirme el endpoint vigente.

## 2. Filtro de categoría por `Ancestors`, no por `Category`

La propuesta filtraba con `Category.startswith("Mac")`. Al inspeccionar el JSON real de MyFixit,
`Category` es el **modelo específico** (p.ej. `"PowerBook G3 Wallstreet"`); la categoría amplia está en
`Ancestors` (`["MacBook", "Mac Laptop", "Mac", "Root"]`). `ingest.iter_guides` filtra por `Ancestors`.

## 3. Matryoshka emulado en el backend abierto

CLIP entrega 512 dims nativas (no 3072). `embed.matryoshka` trunca **y renormaliza** a `EMBED_DIM`:
- backend `clip`: barrido 128 / 256 / 512.
- backend `gemini`: barrido 768 / 1536 / 3072 (`output_dimensionality` nativo).

El punto didáctico (tamaño-vs-calidad) se preserva en ambos.

## 4. Evaluación Plano 1: sin match trivial

Para que la foto no se recupere a sí misma, la consulta-imagen se busca **sólo contra vectores de
texto** (`where={"modality": "text"}` en `evaluate._query_text_only`). Es genuinamente cross-modal
(imagen→texto) y el objetivo (texto del mismo paso) no es trivial.

## 5. Evaluación Plano 2: ANLS propio + sample sintético

MP-DocVQA requiere registro/descarga. Implementamos:
- `evaluate.anls_score` (Levenshtein normalizado con umbral 0.5, criterio oficial DocVQA) — testeado.
- `evaluate.evaluate_docvqa` sobre un JSONL genérico `{question, answers, pages, evidence_page}`.
- Un **mini-sample sintético** (notebook 06) a partir de imágenes ya descargadas, para correr el
  pipeline end-to-end sin la descarga gated. Para datos reales: ver instrucciones en el notebook 06.

## 6. Vectores normalizados + distancia coseno

Todos los embeddings se devuelven L2-normalizados y la colección Chroma usa `hnsw:space=cosine`.

## 7. Robustez

- Imports perezosos (`requests`, `sentence_transformers`, `ollama`, `google-genai`) para que los tests
  deterministas y la importación de módulos no exijan dependencias pesadas.
- `tqdm` opcional (degrada a identidad).
- Pasos sin imagen o con enlaces caídos se saltan sin romper la ingesta.
