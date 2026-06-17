# Asistente de reparación multimodal (RAG) · Gemma + Gemini Embedding

Workshop pedagógico de **RAG multimodal**: el usuario envía una **foto de una pieza** (opcionalmente
con una pregunta) y el sistema recupera el paso de manual correcto y genera instrucciones **citadas**.

- **Recuperación cross-modal** — texto e imagen en un mismo espacio de embeddings → buscar con una foto.
- **Generación abierta/local** — Gemma redacta los pasos citando el manual (`[Guía · paso N]`).
- **Backends intercambiables** — corre 100% local/offline por defecto; Gemini/API es opcional vía `config.py`.
- **Evaluación en dos planos** — Recall@k/MRR intra-dominio (MyFixit) y ANLS end-to-end (MP-DocVQA).

Corpus: **MyFixit** (manuales de iFixit). Diseño detallado en
[`plan_implementacion_rag_multimodal.md`](plan_implementacion_rag_multimodal.md).

## Quickstart

```bash
make setup                       # venv + dependencias
make ingest                      # descarga subconjunto de MyFixit -> data/myfixit/records.jsonl
make index                       # embeddings + Chroma (backend CLIP local, sin credenciales)
make test                        # pytest: deterministas + smoke (Chroma real)

# demo de recuperación cross-modal
.venv/bin/python -m rag_multimodal.retrieve --text "como retiro la bateria"
.venv/bin/python -m rag_multimodal.retrieve --image data/images/<guidid>_<paso>.jpg

# generación citada (requiere Ollama + `ollama pull gemma4:e2b`)
.venv/bin/python -m rag_multimodal.generate --text "¿Cómo retiro la batería?"

make eval                        # Plano 1: Recall@k/MRR (MyFixit) -> outputs/reports/
make eval-docvqa                 # Plano 2: ANLS + Recall@k (MP-DocVQA)
```

> El **camino por defecto no requiere credenciales**: embeddings CLIP locales + Gemma en Ollama.
> Para usar Google: definí `GEMINI_API_KEY` y `RAG_EMBED_BACKEND=gemini` / `RAG_GEN_BACKEND=gemini`
> (ver `.env.example`). **Confirmá el identificador de modelo vigente** antes — están aislados en `config.py`.

## Notebooks (recorrido del workshop)

| # | Notebook | Fase |
|---|---|---|
| 00 | `00_setup_y_verificacion` | Setup y verificación de backends |
| 01 | `01_ingesta_myfixit` | Ingesta + descarga de imágenes |
| 02 | `02_indexacion_multimodal_matryoshka` | Embeddings + Chroma + barrido Matryoshka |
| 03 | `03_retrieval_cross_modal` | Buscar el manual con una foto |
| 04 | `04_generacion_citada_gemma` | Respuesta citada, con vs. sin RAG |
| 05 | `05_evaluacion_recall_mrr` | Plano 1: Recall@k / MRR |
| 06 | `06_evaluacion_mpdocvqa_anls` | Plano 2: ANLS end-to-end |
| 07 | `07_on_device_y_limitaciones` | On-device, latencia, limitaciones |

Los notebooks **vienen ya ejecutados** con outputs reales (de referencia) y se pueden re-correr en
bloque con `make notebooks`. Cada uno sigue un patrón pedagógico (Objetivo · Qué vas a aprender ·
Conceptos clave · Arquitectura · pasos explicados · Ejercicio guiado · Checklist) y enlaza al glosario
de términos en [`docs/CONCEPTOS.md`](docs/CONCEPTOS.md).

> Los outputs guardados se generaron con `gemini-embedding-2` + `gemma4:12b` (para mostrar el potencial
> multimodal real). Si los re-ejecutás con la configuración por defecto (CLIP local), los números serán
> distintos — eso es esperado y está explicado en los notebooks.

## Estructura

```text
config.py                 # strings de modelo, DIM (Matryoshka), rutas, TOP_K, selección de backend
rag_multimodal/
  ingest.py               # Fase 1: parseo MyFixit + imágenes -> records.jsonl
  embed.py                # Fase 2: EmbeddingBackend (clip | gemini), Matryoshka
  index.py                # Fase 2: carga a Chroma (texto + imagen, mismo espacio)
  retrieve.py             # Fase 3: recuperación cross-modal foto/texto
  generate.py             # Fase 4: GenerationBackend (ollama | gemini), prompt citado
  evaluate.py             # Fase 5: Recall@k/MRR (MyFixit) + ANLS (MP-DocVQA)
notebooks/                # 00..07 (workshop, ya ejecutados con outputs de referencia)
docs/CONCEPTOS.md         # glosario de términos (multimodal, Matryoshka, ANLS, Recall@k...)
docs/decisiones.md        # decisiones de diseño y desviaciones vs. la propuesta
tests/                    # pytest deterministas + smoke de integración
data/ · outputs/          # corpus/imágenes/eval · chroma/ + reports/  (se generan; no se versionan)
```

## Arquitectura

```
Foto + pregunta ─► EmbeddingBackend ─► vector ─► Chroma (top-k) ─► Gemma ─► pasos citados
   (CLIP local / Gemini)                          (texto+imagen)    (Ollama / API)
```

Decisiones de diseño y desviaciones vs. la propuesta original: ver
[`docs/decisiones.md`](docs/decisiones.md).

## Configuración rápida (env, prefijo `RAG_`)

| Variable | Default | Qué cambia |
|---|---|---|
| `RAG_EMBED_BACKEND` | `clip` | `clip` (local) o `gemini` |
| `RAG_GEN_BACKEND` | `ollama` | `ollama` (local) o `gemini` |
| `RAG_EMBED_DIM` | nativa | Matryoshka: clip→128/256/512, gemini→768/1536/3072 |
| `RAG_GEMMA_MODEL` | `gemma4:e2b` | etiqueta de Gemma en Ollama (e4b/12b = más calidad) |
| `RAG_INGEST_CATEGORY` / `RAG_INGEST_LIMIT` | `Mac` / `30` | recorte del corpus |
| `RAG_TOP_K` | `5` | vecinos recuperados |

## Licencias

MyFixit/iFixit: Creative Commons no comercial (uso pedagógico). MP-DocVQA: investigación.
Gemma: Apache 2.0. Gemini: términos de Google. Ver `plan_implementacion_rag_multimodal.md` §11.
