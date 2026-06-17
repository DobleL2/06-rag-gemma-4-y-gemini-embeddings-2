# Plan de implementación — Asistente de reparación multimodal (RAG)

**Proyecto:** Asistente de reparación que recupera manuales ilustrados a partir de una foto + pregunta y genera instrucciones citadas.
**Modelos núcleo:** Gemini Embedding 2 (recuperación multimodal) · Gemma 4 (generación abierta / on-device)
**Corpus:** MyFixit (manuales de iFixit) · **Evaluación:** MP-DocVQA (primaria) / MMLongBench-Doc (avanzada)
**Versión del documento:** 1.0 · **Fecha:** 17-jun-2026 · **Estado:** propuesta técnica

---

## 1. Resumen ejecutivo

Se construye un sistema de *Retrieval-Augmented Generation* (RAG) **multimodal** sobre manuales de reparación ilustrados. El usuario envía una **foto de una pieza** (opcionalmente con una pregunta en texto) y el sistema:

1. Convierte la consulta a un vector con **Gemini Embedding 2**.
2. Busca, en una base de datos vectorial, los fragmentos de manual (texto y/o imágenes) más cercanos en el mismo espacio.
3. Pasa esos fragmentos como contexto a **Gemma 4**, que redacta los pasos de reparación citando el manual de origen.

El valor pedagógico es que cada modelo cubre una mitad del sistema y la elección no es arbitraria: la **multimodalidad** de Gemini Embedding 2 es lo que permite buscar con una foto, y el carácter **abierto y desplegable en el borde** de Gemma 4 es lo que permite el patrón "recuperación en la nube + generación privada/local".

**Entregable final:** un pipeline reproducible (ingesta → indexación → recuperación → generación → evaluación) con métricas de recuperación y de respuesta medibles contra un benchmark estándar.

---

## 2. Objetivos y alcance

### 2.1 Objetivos
- **Pedagógico:** ilustrar, de punta a punta, un RAG multimodal moderno y la división de responsabilidades entre un modelo de *embeddings* y un modelo generativo.
- **Técnico:** entregar un sistema funcional que, dada una foto + pregunta, recupere la página/paso correcto y genere una respuesta fundamentada y citada.
- **Medible:** reportar `Recall@k` de recuperación y exactitud de respuesta (ANLS) sobre un conjunto de evaluación con verdad de referencia.

### 2.2 Dentro del alcance
- Un dominio acotado del corpus MyFixit (ver 2.4).
- Indexación de texto **y** figuras en un espacio unificado.
- Recuperación cross-modal (consulta-imagen → documento-texto/imagen).
- Generación con Gemma 4 en local (Ollama) y, opcionalmente, vía API gestionada.
- Evaluación cuantitativa en dos planos (sección 7, Fase 5).

### 2.3 Fuera del alcance (por ahora)
- Reentrenamiento o *fine-tuning* de Gemma 4.
- Interfaz de usuario de producción (basta una CLI o un notebook).
- Datos de mantenimiento real / triaje predictivo (extensión futura, sección 12).

### 2.4 Acotamiento recomendado del dominio
MyFixit trae ~31.601 manuales en 15 categorías de dispositivos. **No los uses todos.** Para la primera iteración:

- **Opción A (recomendada):** categoría **Mac Laptop**, que es la única con anotaciones humanas (≈1.497 manuales, ≈36.659 pasos con herramienta, partes desensambladas y verbos de remoción). Las anotaciones facilitan construir verdad de referencia.
- **Opción B:** 2–3 categorías de un mismo tipo (p. ej. teléfonos) para tener variedad sin explotar el tamaño.

Empieza con un subconjunto de **20–50 guías** para iterar rápido y luego escala.

---

## 3. Arquitectura de la solución

```
                      ┌─────────────────────────────┐
   Foto + pregunta ──►│      Gemini Embedding 2      │
                      │  (consulta → vector unificado)│
                      └───────────────┬─────────────┘
                                      │ vector de consulta
                                      ▼
   Corpus MyFixit                ┌──────────────┐
   (texto + figuras) ──embed──►  │  Base vectorial │  búsqueda por
                                 │ (Chroma/Qdrant) │  similitud (top-k)
                                 └───────┬────────┘
                                         │ fragmentos recuperados
                                         ▼
                                 ┌──────────────┐
                                 │   Gemma 4    │  genera respuesta
                                 │ (on-device / │  fundamentada + citas
                                 │  API)        │
                                 └───────┬──────┘
                                         ▼
                          Instrucciones paso a paso + cita del manual
```

**Roles:**

| Componente | Responsabilidad | Por qué este |
|---|---|---|
| Gemini Embedding 2 | Convertir consulta y corpus a vectores en un espacio **único** texto+imagen | Único modelo del proyecto que indexa imágenes y texto juntos |
| Base vectorial | Almacenar embeddings y resolver vecinos más cercanos | Búsqueda por similitud eficiente |
| Gemma 4 | Razonar sobre el contexto recuperado y redactar la respuesta | Abierto (Apache 2.0), corre local/offline, contexto largo |

**Características técnicas relevantes a tener presentes durante el diseño:**

- **Gemini Embedding 2** mapea texto, imágenes, video, audio y documentos a un espacio común; por llamada admite hasta ~8.192 tokens de texto, 6 imágenes, 120 s de video, 180 s de audio o 6 páginas de PDF. Salida por defecto de **3.072 dimensiones**, truncable a 768 / 1536 / 3072 (técnica Matryoshka) para ahorrar almacenamiento sin perder casi calidad. Disponible vía Gemini API y Vertex AI.
- **Gemma 4** (Apache 2.0) viene en cuatro tamaños: **E2B** (~2,3B), **E4B** (~4,5B), **26B MoE** (~4B activos) y **31B Dense**. Contexto de hasta **256K**, entrada multimodal (texto/imagen/audio/video), 140+ idiomas. Se ejecuta desde un teléfono hasta una sola GPU; on-device vía MediaPipe/LiteRT; frameworks: Transformers, vLLM, llama.cpp, MLX, Ollama, etc. (Sin salida de voz nativa.)

> **Nota sobre identificadores de modelo:** los strings exactos (`gemini-embedding-2`, etiqueta de Gemma 4 en Ollama/Hugging Face) cambian con frecuencia. Confirmá el identificador vigente en la documentación oficial antes de correr el código.

---

## 4. Stack tecnológico y prerrequisitos

### 4.1 Software

| Capa | Tecnología sugerida | Notas |
|---|---|---|
| Lenguaje | Python 3.11+ | |
| SDK de embeddings | `google-genai` (Gemini API) | API key requerida |
| Base vectorial | **ChromaDB** (inicio) → Qdrant/pgvector (escala) | Chroma es local y sin servidor |
| Runtime de Gemma 4 | **Ollama** (local) o vLLM (servidor) | Vertex AI como alternativa gestionada |
| Manejo de PDF/imagen | `pillow`, `requests`, `pdf2image` | descarga y normalización de imágenes |
| Evaluación | `numpy`, scripts oficiales del benchmark | métricas Recall@k / ANLS |

### 4.2 Credenciales y hardware
- **`GEMINI_API_KEY`** (variable de entorno). Costo de referencia de embeddings ≈ $0,20 por millón de tokens; presupuestá en consecuencia el indexado del corpus.
- **Para Gemma 4 local:** E4B corre en una laptop/GPU modesta; 31B Dense pide una GPU de datacenter (clase H100) o cuantización. Elegí el tamaño según hardware (ver Fase 6).

### 4.3 Instalación base

```bash
python -m venv .venv && source .venv/bin/activate
pip install google-genai chromadb pillow requests pdf2image numpy tqdm
# Gemma 4 local:
# instalar Ollama (https://ollama.com) y luego:
ollama pull gemma4   # confirmar la etiqueta/tamaño exacto en la doc
export GEMINI_API_KEY="..."
```

---

## 5. Datos del proyecto

### 5.1 Corpus — MyFixit
- **Qué es:** ~31.601 manuales de reparación extraídos de iFixit, en 15 categorías. Formato **JSON**: cada guía trae título, categoría, herramientas, y una lista de **pasos**; cada paso incluye texto y **URLs de imágenes**.
- **Dónde:** repositorio `rub-ksv/MyFixit-Dataset` en GitHub.
- **Por qué encaja:** corpus e imágenes vienen **emparejados** en una sola descarga; cada paso tiene su foto, lo que da pares foto↔texto "gratis" para la recuperación cross-modal.
- **Licencia:** contenido de iFixit bajo Creative Commons no comercial / compartir-igual. Apto para uso pedagógico; revisar antes de uso comercial.

### 5.2 Evaluación — MP-DocVQA / MMLongBench-Doc
Se usan benchmarks que **ya traen documentos + preguntas + respuestas + página de evidencia**, lo que evita etiquetar a mano.

- **MP-DocVQA (primario):** preguntas de un solo salto sobre un PDF de hasta ~20 páginas. Métrica oficial: **ANLS** (similitud de Levenshtein normalizada promedio). Es el más simple → ideal para la primera medición.
- **MMLongBench-Doc (avanzado):** ~130 PDFs largos (≈49 páginas de media) con ~1.062 preguntas anotadas por expertos; la evidencia está repartida entre texto, imagen, gráfico, tabla y layout, con número de página. Métrica: *generalized accuracy*. Resérvalo para validar el pipeline en condiciones difíciles.

### 5.3 Diseño de evaluación en dos planos
El corpus (MyFixit) y los benchmarks (MP-DocVQA/MMLongBench-Doc) **son distintos**; por eso la evaluación tiene dos planos complementarios:

1. **Recuperación cross-modal, en el dominio (MyFixit, auto-supervisado):** para cada paso, su **foto** es la consulta y su **guía/paso** es el objetivo correcto. Se mide `Recall@k` y `MRR`: ¿el sistema recupera la guía/paso correcto a partir de la imagen?
2. **End-to-end, en benchmark estándar (MP-DocVQA):** se indexan las páginas del benchmark, se corren sus preguntas y se mide **ANLS** de la respuesta de Gemma 4 y `Recall@k` contra la página de evidencia anotada. Esto da un número comparable con la literatura.

---

## 6. Estructura del repositorio

```
rag-reparacion/
├── README.md
├── requirements.txt
├── config.py                  # claves, dimensiones, tamaños de modelo
├── data/
│   ├── myfixit/               # JSON crudo del corpus
│   ├── images/                # imágenes descargadas (por guía/paso)
│   └── eval/                  # MP-DocVQA / MMLongBench-Doc
├── src/
│   ├── ingest.py              # Fase 1: parseo + descarga + chunking
│   ├── index.py               # Fase 2: embeddings + carga a vector DB
│   ├── retrieve.py            # Fase 3: recuperación cross-modal
│   ├── generate.py            # Fase 4: prompt + Gemma 4
│   └── evaluate.py            # Fase 5: Recall@k, MRR, ANLS
├── notebooks/
│   └── demo.ipynb             # recorrido interactivo de extremo a extremo
└── outputs/
    ├── chroma/                # base vectorial persistida
    └── reports/               # resultados de evaluación
```

---

## 7. Fases de implementación

### Fase 0 — Setup (0,5 día)
- Crear entorno virtual e instalar dependencias (sección 4.3).
- Configurar `GEMINI_API_KEY` e instalar Ollama + descargar Gemma 4.
- **Criterio de salida:** una llamada de prueba al endpoint de embeddings y un `ollama run` responden correctamente.

---

### Fase 1 — Ingesta y preprocesamiento (1–2 días)
Parsear el JSON de MyFixit, descargar imágenes y construir "registros" indexables. Cada registro = un fragmento recuperable (un paso, con su texto y su imagen).

```python
# src/ingest.py  (ilustrativo; confirmá los nombres de campo con el JSON real)
import json, os, requests
from pathlib import Path

def load_guides(path, category=None, limit=None):
    guides = [json.loads(l) for l in open(path, encoding="utf-8")]
    if category:
        guides = [g for g in guides if g.get("Category", "").startswith(category)]
    return guides[:limit] if limit else guides

def build_records(guides, img_dir="data/images"):
    Path(img_dir).mkdir(parents=True, exist_ok=True)
    records = []
    for g in guides:
        for step in g.get("Steps", []):
            text = " ".join(step.get("Text_raw", step.get("Lines", []))) if isinstance(
                step.get("Lines"), list) else step.get("Text_raw", "")
            img_path = None
            for url in step.get("Images", []) or []:
                fn = f"{g['Guidid']}_{step['Order']}.jpg"
                dest = os.path.join(img_dir, fn)
                if not os.path.exists(dest):
                    try:
                        r = requests.get(url, timeout=20)
                        if r.ok:
                            open(dest, "wb").write(r.content)
                    except Exception:
                        pass
                img_path = dest if os.path.exists(dest) else None
                break  # una imagen por paso para empezar
            records.append({
                "id": f"{g['Guidid']}-{step['Order']}",
                "guide": g["Title"], "category": g.get("Category"),
                "step": step["Order"], "text": text,
                "image": img_path, "url": g.get("Url"),
            })
    return records
```

**Decisiones de chunking:** empezar con **1 paso = 1 fragmento** (granularidad natural de un manual de reparación). Más adelante, comparar contra fragmentos por página o por ventana de N tokens.

**Criterio de salida:** un `records.jsonl` con texto + ruta de imagen por paso y las imágenes descargadas.

---

### Fase 2 — Indexación con Gemini Embedding 2 (1–2 días)
Generar embeddings de texto y de imágenes en el **mismo espacio** y cargarlos a la base vectorial.

```python
# src/index.py  (ilustrativo; verificá la firma multimodal en la doc vigente)
from google import genai
from google.genai import types
import chromadb, base64

client = genai.Client()  # usa GEMINI_API_KEY
DIM = 1536  # Matryoshka: 768 / 1536 / 3072 según costo-calidad

def embed_text(text):
    r = client.models.embed_content(
        model="gemini-embedding-2",
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT", output_dimensionality=DIM),
    )
    return r.embeddings[0].values

def embed_image(path):
    data = base64.b64encode(open(path, "rb").read()).decode()
    part = types.Part.from_bytes(data=data, mime_type="image/jpeg")
    r = client.models.embed_content(
        model="gemini-embedding-2",
        contents=part,
        config=types.EmbedContentConfig(output_dimensionality=DIM),
    )
    return r.embeddings[0].values

def build_index(records, persist="outputs/chroma"):
    db = chromadb.PersistentClient(path=persist)
    col = db.get_or_create_collection("manuales")
    for rec in records:
        # vector de texto
        col.add(ids=[rec["id"] + "-t"], embeddings=[embed_text(rec["text"])],
                documents=[rec["text"]], metadatas=[{**rec, "modality": "text"}])
        # vector de imagen (en el MISMO espacio → cross-modal)
        if rec["image"]:
            col.add(ids=[rec["id"] + "-i"], embeddings=[embed_image(rec["image"])],
                    documents=[rec["text"]], metadatas=[{**rec, "modality": "image"}])
    return col
```

**Punto didáctico:** correr el indexado con `DIM = 768`, `1536` y `3072` y registrar tamaño en disco y calidad de recuperación. Es la demostración concreta de Matryoshka.

**Criterio de salida:** base vectorial persistida con vectores de texto e imagen del subconjunto elegido.

---

### Fase 3 — Recuperación cross-modal (1 día)
Embeber la consulta (foto y/o texto) y traer los `k` vecinos más cercanos.

```python
# src/retrieve.py
def retrieve(col, image_path=None, query_text=None, k=5):
    if image_path:
        qvec = embed_image(image_path)
    else:
        # consulta de texto → task_type RETRIEVAL_QUERY
        r = client.models.embed_content(
            model="gemini-embedding-2", contents=query_text,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY", output_dimensionality=DIM))
        qvec = r.embeddings[0].values
    res = col.query(query_embeddings=[qvec], n_results=k)
    return list(zip(res["documents"][0], res["metadatas"][0], res["distances"][0]))
```

**Mejoras opcionales:** reordenamiento (*reranking*) del top-k; fusión de resultados cuando hay foto **y** texto; deduplicación por guía.

**Criterio de salida:** dada una foto de prueba, el sistema devuelve los pasos/guías más relevantes con su distancia.

---

### Fase 4 — Generación con Gemma 4 (1–2 días)
Construir el prompt con los fragmentos recuperados y pedir una respuesta **fundamentada y citada**.

```python
# src/generate.py
import ollama

PROMPT = """Eres un asistente de reparación. Responde SOLO con la información del
contexto. Si el contexto no alcanza, dilo. Cita la guía y el paso entre corchetes.

Pregunta: {q}

Contexto:
{ctx}

Respuesta (pasos numerados, con citas [Guía · paso N]):"""

def answer(question, retrieved, image_path=None, model="gemma4"):
    ctx = "\n\n".join(
        f"[{m['guide']} · paso {m['step']}] {doc}" for doc, m, _ in retrieved)
    msg = {"role": "user", "content": PROMPT.format(q=question, ctx=ctx)}
    if image_path:
        msg["images"] = [image_path]   # Gemma 4 acepta imagen de entrada
    return ollama.chat(model=model, messages=[msg])["message"]["content"]
```

**Puntos didácticos:** mostrar el efecto de la **ventana de contexto** (256K permite meter guías enteras); contrastar respuestas *con* y *sin* contexto recuperado para evidenciar el aporte del RAG; forzar el formato de cita para trazabilidad.

**Criterio de salida:** dada foto + pregunta, Gemma 4 entrega pasos citando el manual.

---

### Fase 5 — Evaluación (2–3 días)
Implementar los dos planos de la sección 5.3.

**Plano 1 — Recuperación en MyFixit (auto-supervisado):**

```python
# src/evaluate.py  (esquema)
def recall_at_k(col, holdout, k=5):
    hits = 0
    for rec in holdout:               # rec["image"] = consulta, rec["id"] = correcto
        res = retrieve(col, image_path=rec["image"], k=k)
        ids = [m["id"] for _, m, _ in res]
        hits += int(rec["id"] in ids)
    return hits / len(holdout)
```
Reportar `Recall@1/5/10` y `MRR`. Mantener un *holdout* que NO se indexó como objetivo trivial.

**Plano 2 — End-to-end en MP-DocVQA:**
1. Convertir las páginas PDF a imagen (`pdf2image`, DPI ≈ 144) e indexarlas.
2. Para cada pregunta: recuperar top-k páginas → generar respuesta con Gemma 4.
3. Calcular **ANLS** contra la respuesta de referencia (usar el script oficial del benchmark) y `Recall@k` contra la página de evidencia.

**Criterio de salida:** un reporte (`outputs/reports/`) con las métricas y, deseable, un ablation: texto-solo vs. multimodal, y `DIM` 768/1536/3072.

---

### Fase 6 — Despliegue / variante on-device (1–2 días, opcional)
Demostrar el patrón "recuperación en nube + generación local".

| Variante de Gemma 4 | Dónde corre | Caso |
|---|---|---|
| E2B / E4B | laptop, móvil, single-GPU modesta | técnico en campo, sin conexión |
| 26B MoE (~4B activos) | una GPU de consumo/servidor | buen costo-rendimiento |
| 31B Dense | GPU de datacenter / cuantizado | máxima calidad |

Opciones de runtime: **Ollama** (local simple), **vLLM/SGLang** (servidor de alto throughput), **LiteRT/MediaPipe** (on-device real). Discutir latencia y privacidad (los manuales y fotos pueden no salir del dispositivo).

**Criterio de salida:** la misma demo corriendo con Gemma 4 local y una nota comparativa de latencia entre tamaños.

---

## 8. Métricas de éxito

| Métrica | Qué mide | Objetivo inicial |
|---|---|---|
| `Recall@5` (cross-modal, MyFixit) | Recupera la guía/paso correcto desde la foto | > 0,70 |
| `MRR` | Posición media del resultado correcto | > 0,55 |
| `ANLS` (MP-DocVQA) | Calidad de la respuesta final | comparable a baselines <10B |
| Tasa de citas válidas | % de respuestas con cita rastreable al manual | > 0,90 |
| Latencia end-to-end | Tiempo foto→respuesta | reportar por variante |

> Los objetivos son puntos de partida; lo importante pedagógicamente es **medir, comparar variantes y explicar las diferencias**, no alcanzar un número fijo.

---

## 9. Cronograma e hitos

| Semana | Fases | Hito |
|---|---|---|
| 1 | 0 + 1 | Entorno listo; corpus parseado e imágenes descargadas |
| 2 | 2 + 3 | Índice multimodal y recuperación cross-modal funcionando |
| 3 | 4 | Generación citada con Gemma 4 end-to-end |
| 4 | 5 | Reporte de evaluación (Recall@k + ANLS) |
| 5 | 6 + cierre | Variante on-device + documentación final |

*(Estimación para una persona a tiempo parcial; comprimible a ~2 semanas a tiempo completo.)*

---

## 10. Riesgos y mitigaciones

| Riesgo | Impacto | Mitigación |
|---|---|---|
| Cambian los identificadores de modelo / firma de API | Código no corre | Aislar strings en `config.py`; verificar doc oficial al inicio |
| Imágenes de MyFixit con enlaces caídos | Pares incompletos | Descargar y cachear localmente; saltar pasos sin imagen |
| Costo de embeddings al indexar todo el corpus | Presupuesto | Acotar dominio (20–50 guías); usar `DIM=768` en pruebas |
| Esquema JSON real distinto al supuesto | Parser falla | Inspeccionar 2–3 registros antes de codificar `ingest.py` |
| Hardware insuficiente para 31B | No corre local | Usar E4B/26B-MoE o cuantización; o API gestionada |
| Mismatch dominio corpus vs. benchmark | Métrica confusa | Mantener separados los dos planos de evaluación (5.3) |

---

## 11. Consideraciones de licencias
*(No es asesoría legal; verificar cada licencia antes de redistribuir o usar comercialmente.)*

- **MyFixit / iFixit:** Creative Commons no comercial / compartir-igual → apto para proyecto pedagógico.
- **MP-DocVQA / MMLongBench-Doc:** licencias típicamente de **solo investigación**.
- **Gemma 4:** Apache 2.0 (permisiva, uso comercial permitido).
- **Gemini Embedding 2:** servicio bajo los términos de Google; el usuario es responsable de los datos que sube.

---

## 12. Extensiones futuras
- **Triaje con registros reales:** sumar bitácoras de **MaintNet** (aviación/automotriz/instalaciones) para priorización o detección de fallas.
- **Corpus de dominio público:** incorporar manuales técnicos de gobierno (dominio público) para equipo civil (vehículos, generadores, HVAC).
- **Reranking aprendido** y *query expansion* multimodal.
- **Evaluación de fidelidad** (groundedness): detectar respuestas no soportadas por el contexto.
- **UI ligera** (web/móvil) con captura de cámara.

---

## 13. Referencias

- Gemini Embedding 2 — Gemini API docs: https://ai.google.dev/gemini-api/docs/embeddings
- Gemini Embedding 2 — anuncio: https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-embedding-2/
- Gemma 4 — anuncio para desarrolladores: https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/
- MyFixit Dataset (GitHub): https://github.com/rub-ksv/MyFixit-Dataset
- M3DocRAG (pipeline de referencia, GitHub): https://github.com/bloomberg/m3docrag
- M3DocRAG + benchmarks MP-DocVQA / MMLongBench-Doc / M3DocVQA (paper): https://arxiv.org/abs/2411.04952
- M3DocRAG — sitio del proyecto (describe los tres benchmarks): https://m3docrag.github.io/
- ChromaDB: https://www.trychroma.com · Ollama: https://ollama.com
