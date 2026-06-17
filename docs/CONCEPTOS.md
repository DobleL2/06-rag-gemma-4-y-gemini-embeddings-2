# Glosario de conceptos — RAG multimodal

Referencia rápida de los términos del workshop 06. Cada notebook enlaza aquí desde su sección
**Conceptos clave**. Ordenado por el flujo del pipeline, no alfabéticamente.

---

## Fundamentos

### Embedding
Vector de números (p.ej. 3072 valores) que representa el *significado* de un texto o una imagen. La
idea central: **cosas parecidas → vectores cercanos**. En vez de comparar palabras letra por letra,
comparamos vectores, lo que captura similitud semántica ("batería" ≈ "pila").

### Espacio de embeddings
El "mapa" donde viven todos los vectores. Dos contenidos están cerca en ese mapa si el modelo los
considera semánticamente similares. La búsqueda RAG es, literalmente, *buscar los vecinos más cercanos*
en ese mapa.

### Embedding multimodal
Un modelo de embeddings que mapea **distintos tipos de dato** (texto, imagen, audio, video) al
**mismo** espacio. `gemini-embedding-2` es multimodal: una foto y una frase pueden caer cerca si hablan
de lo mismo.

### Espacio compartido (texto + imagen)
Consecuencia de lo anterior: como la foto de una batería y el texto "retira la batería" caen en el
mismo espacio, **podés buscar texto con una imagen**. Sin un espacio compartido, los vectores de imagen
y de texto serían "idiomas" distintos y no se podrían comparar.

### Búsqueda cross-modal
Recuperar contenido de **una modalidad usando otra** como consulta. En este proyecto: foto de una pieza
→ recupera el paso de manual (texto) correcto. Es la capacidad estrella que habilita el embedding
multimodal.

---

## Recuperación (retrieval)

### Distancia coseno
Forma de medir cuán cerca están dos vectores: mide el **ángulo** entre ellos, no su magnitud. Si los
vectores están normalizados (norma 1), `distancia_coseno = 1 - similitud_coseno`. Valores chicos =
más parecidos. Chroma la usa con `metadata={"hnsw:space": "cosine"}`.

### Normalización L2
Escalar un vector para que su longitud sea 1. Hace que la comparación dependa solo de la *dirección*
(el significado) y no del *tamaño*. Todos los embeddings del proyecto se devuelven normalizados.

### `task_type` (RETRIEVAL_DOCUMENT vs RETRIEVAL_QUERY)
Gemini permite decirle al modelo **para qué** es el embedding. Los documentos del corpus se embeben con
`RETRIEVAL_DOCUMENT` y las preguntas con `RETRIEVAL_QUERY`. El modelo ajusta ligeramente el vector
según el rol, mejorando el match pregunta↔documento.

### top-k
Los `k` resultados más cercanos que devuelve la búsqueda (p.ej. top-5). Subir `k` mejora la chance de
incluir el correcto (más recall) pero mete más ruido en el contexto del generador.

### Matryoshka (dimensiones anidadas)
Técnica por la que un embedding se entrena de forma que sus **primeras** dimensiones ya concentran la
mayor parte del significado. Permite **truncar** el vector (3072 → 1536 → 768) y renormalizar, ahorrando
almacenamiento y cómputo con **pérdida mínima** de calidad. En este proyecto se demuestra indexando una
vez a 3072 y derivando las dims menores sin volver a llamar a la API.

---

## Generación

### RAG (Retrieval-Augmented Generation)
Arquitectura donde el LLM **no responde solo de memoria**: primero se recuperan fragmentos relevantes de
una base documental y se le entregan como contexto. Reduce alucinaciones y permite citar fuentes.

### Grounding (fundamentación)
Que la respuesta esté **respaldada por el contexto recuperado**, no inventada. Se fuerza con el prompt
("responde solo con el contexto") y se verifica con las citas.

### Cita / trazabilidad
Marca que conecta cada afirmación con su fuente, aquí en formato `[Guía · paso N]`. Permite al usuario
verificar de dónde salió cada instrucción. Una respuesta sin citas no es auditable.

### Ventana de contexto
Cantidad máxima de tokens que el modelo puede leer de una vez. Gemma 4 admite **256K** tokens, lo que
permite meter guías enteras como contexto. Si el contexto excede la ventana, hay que recortar/resumir.

### On-device / local
Ejecutar el modelo generativo en tu propia máquina (vía Ollama) en lugar de una API. Ventajas:
privacidad (la foto/manual no salen del equipo), costo cero por uso, funciona offline. El patrón del
proyecto es **recuperación en la nube + generación local**.

---

## Evaluación

### Holdout
Conjunto de prueba que se **aparta** para evaluar de forma justa. En el Plano 1, la foto de cada paso es
la consulta y se busca solo contra los vectores de **texto** (no contra su propia imagen), para que el
acierto no sea trivial.

### Recall@k
De todas las consultas, qué **fracción** recupera el objetivo correcto dentro del top-k. Recall@5 = 0.30
significa que en el 30% de los casos el resultado correcto está entre los primeros 5. Mide *cobertura*.

### MRR (Mean Reciprocal Rank)
Promedio de `1/posición` del primer resultado correcto. Premia que el correcto aparezca **arriba**:
estar en la posición 1 vale 1.0, en la 2 vale 0.5, en la 5 vale 0.2. Mide *calidad del orden*.

### ANLS (Average Normalized Levenshtein Similarity)
Métrica oficial de DocVQA para respuestas de texto. Compara la respuesta generada con la de referencia
usando **distancia de edición normalizada** (qué fracción de caracteres hay que cambiar). Tolera
diferencias menores de formato; por debajo de un umbral (0.5) la cuenta como 0. 1.0 = idéntica.

### Evaluación en dos planos
Como el corpus (MyFixit) y el benchmark (MP-DocVQA) son dominios distintos, se evalúa por separado:
**Plano 1** mide la recuperación cross-modal dentro del dominio; **Plano 2** mide la respuesta
end-to-end contra un benchmark estándar comparable con la literatura.

---

## Operación y costos

### Free tier vs. paid tier
El nivel gratuito de la API de Gemini no cobra dinero pero **limita las requests por día** (1.000/día
para `gemini-embedding-2`). El nivel pago (tarjeta vinculada) elimina ese límite diario y cobra por
token.

### Rate limit / cuota
Tope de cuántas requests podés hacer por minuto o por día. Al superarlo, la API responde **HTTP 429
RESOURCE_EXHAUSTED**. Indexar corpus grandes requiere planificar la cuota o usar la Batch API.

### Costo por token
Los embeddings se cobran por **token**, no por request: ~$0.20 / 1M tokens de texto y ~$0.45 / 1M de
imagen para `gemini-embedding-2`. Un paso de manual cuesta fracciones de centavo; el truco para abaratar
es no re-embeber lo que ya está indexado (p.ej. reusar vectores en la evaluación y derivar dims por
truncado).

### Batch API
Modo asíncrono de la API con **~50% de descuento** en embeddings de texto, a cambio de no recibir el
resultado al instante. Útil para indexar corpus grandes sin urgencia.
