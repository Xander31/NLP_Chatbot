# Chatbot de recetas con citas

Proyecto de PLN (Máster en IA Aplicada, UC3M): chatbot que responde preguntas sobre **recetas de cocina en español** citando las recetas en que se basa.

- **Hito 1 (hecho):** baseline de recuperación con TF-IDF y BM25, evaluado con Recall@K y MRR. Ver [`MILESTONE_1.md`](MILESTONE_1.md) y [`notebooks/Milestone_1.ipynb`](notebooks/Milestone_1.ipynb).
- **Hito 2:** RAG (búsqueda densa con Chroma, híbrida y con re-ranking + `qwen3:8b` que cita sus fuentes) comparado con el baseline sobre las mismas consultas. Ver [`MILESTONE_2.md`](MILESTONE_2.md) y [`notebooks/Milestone_2.ipynb`](notebooks/Milestone_2.ipynb).

Seguimos el notebook del profesor (*Text Vectorization I*, sección 4) siempre que es posible; las desviaciones se justifican abajo y en `MILESTONE_1.md`.

## Puesta en marcha
Con [uv](https://docs.astral.sh/uv/), desde la raíz del repo:
```bash
uv venv --python 3.12
.venv\Scripts\activate        # en Linux o macOS: source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu128   # Hito 2: GPU NVIDIA (RTX 50xx necesita CUDA 12.8)
uv pip install -r requirements.txt
```
Activa el entorno antes de instalar: si hay otro entorno activado, `uv pip` instala en ese.
En VS Code hay que seleccionar el intérprete de `.venv`. Para volver a generar las consultas hace falta además [Ollama](https://ollama.com/download).

**Hito 2: clave del servidor de LLMs de la UC3M.** La clave (enunciado del proyecto, S7) se lee de la variable de entorno `UC3M_LLM_KEY` y **nunca se escribe en el repo**. En Windows, una vez: `setx UC3M_LLM_KEY "<clave>"` y abrir una terminal nueva (en Linux o macOS: `export UC3M_LLM_KEY=...`). Comprobación: `python src/llm.py`.

## Pipeline
| # | Script | Salida | Estado |
|---|---|---|---|
| 1 | `src/download.py` | `data/dataset.csv` | ✅ |
| 2 | `src/build_collection.py` | `data/processed/chunks.jsonl` | ✅ |
| 3 | `src/preprocess.py --n-process 4` | `tokens.jsonl`, `phrases.model`, `dictionary.dict` | ✅ |
| 4 | `src/generate_queries.py --model … --output data/queries_candidates.jsonl` y luego `--finalize data/queries_candidates.jsonl` | `data/queries_candidates.jsonl` y `queries.jsonl` | ✅ |
| 5 | `src/retrieval.py "consulta"` | Búsqueda con todos los métodos | ✅ |
| 6 | `src/evaluate.py` (`--sparse-only`: solo TF-IDF y BM25) | Tabla única de Recall@K y MRR, `results/retrieval/` | Hito 2 |
| 7 | `src/index_dense.py --model bge-m3` (y `--model e5-base`) | Embeddings + Chroma en `data/processed/chroma_db/`, `results/retrieval/index_*.json` | Hito 2 |
| 8 | `src/rag.py "pregunta"` | Respuesta del chatbot con citas | Hito 2 |
| 9 | `src/eval_generation.py` (`--limit 5` para probar) | Métricas por requisito, juez y errores, `results/generation/` | Hito 2 |
| 10 | `src/ambiguous_queries.py` | Borrador de consultas ambiguas con varias recetas relevantes, `data/eval/queries_multi_draft.jsonl` | Hito 2 |

Orden del Hito 2: 1 → 2 → 3 → 6 `--sparse-only` → 7 → 6 → 9. El 7 necesita la GPU y el 9 el servidor de la UC3M. Todos los scripts se ejecutan desde la raíz del repo y son deterministas. Volver a generar las consultas (paso 4) sobrescribe las marcas `discard` de la revisión manual.

## Decisiones

**1. Dataset.** [`somosnlp/recetas-cocina`](https://huggingface.co/datasets/somosnlp/recetas-cocina) (MIT), con la versión fijada y verificada por SHA-256 para que los `doc_id` sean reproducibles. El CSV no se sube al repo.

**2. Filtrado.** 28.238 recetas → sin nulos: 22.640 → sin duplicados (`ingredients`, `steps`): 19.410 → **≤ 400 palabras: 17.505** (90,2 %). 400 es el límite superior del fragmento recomendado (200–400).

**3. Unidad de indexación.** Una receta = un fragmento (`doc_00001_c00`), con el texto `Receta / Ingredientes / Preparación`. `chunks.jsonl` es la colección de trabajo y **se sube al repo**: es la referencia de los `relevant_ids`.

**4. Títulos genéricos.** 1.238 recetas (7 %) tenían como título un eslogan («¡Receta FÁCIL y RÁPIDA!»). Se detectan porque no comparten ninguna palabra con la URL, y se corrigen con el nombre del plato sacado de ella: `Canelones de ricota (¡Listos en 30 minutos!)`. El original se guarda en `original_title`.

**5. Preprocesado.** spaCy → n-gramas → diccionario, como el notebook, con estas adaptaciones al español:
- modelo `es_core_news_md` (el pequeño lematizaba mal: «cebolla» → `cebollo`);
- minúsculas antes de spaCy, para que «Arepas» y «arepas» den el mismo lema;
- sin tildes en los lemas, para que `limon` case con `limón`;
- se quitan las etiquetas del fragmento y se separan los verbos con pronombre (`hacer el` → `hacer`);
- stopwords de spaCy más una lista corta del dominio (nunca ingredientes).

Parámetros del notebook: `Phrases(min_count=2, threshold=20)` y `filter_extremes(no_below=4, no_above=0.80)`. Resultado: ~96 lemas por receta y un diccionario de 11.201 términos.

**6. Consultas de prueba.** Cada consulta describe una única receta relevante (como en el notebook), generada con un LLM local a partir de 100 recetas al azar (`SEED = 42`).
- **Modelo: `qwen3.5:9b-q4_K_M`** (Ollama). Lo comparamos con `gemma4:12b-it-q4_K_M` sobre las mismas 10 recetas: Qwen fue más preciso y específico (Gemma daba consultas vagas, como «guiso de legumbres con marisco») y más rápido (6,8 frente a 10,8 s por consulta), con un solapamiento similar (66 % frente a 60 %) y ninguna copia literal en ninguno de los dos. Resultados en [`results/query_model_selection/`](results/query_model_selection/).
- **Cinco tipos de consulta**, 20 de cada, basados en los casos de uso del chatbot: `busqueda` (frase sin verbo), `ingredientes`, `duda` sobre un detalle de la receta, `restriccion` (dieta, técnica u ocasión) y `compra`. Cada consulta guarda su tipo para analizar los resultados por tipo. Los casos con varias recetas correctas (comparar, sustituciones) o ninguna (preguntas sin respuesta) quedan para el Hito 2.
- **Para no favorecer a TF-IDF y BM25:** el prompt prohíbe copiar el título o frases de la receta y pide describir con otras palabras, manteniendo rasgos que identifiquen la receta.
- **Revisión** apoyada en métricas: % de lemas copiados, palabras seguidas copiadas y longitud. Las consultas vagas no saltan ningún aviso: hay que leerlas. Claude hizo una primera revisión de las 100 consultas y una segunda de las descartadas; revisamos a mano muchas de ellas.
- **Resultado de la revisión:** quedan **69** consultas en `queries.jsonl`. De las 31 descartadas, 30 son ambiguas (otra receta responde igual de bien) y 1 pregunta un dato que la receta no contiene; 1 de las ambiguas tiene además ese segundo problema. Detalle en [`results/query_review/revision_consultas.md`](results/query_review/revision_consultas.md).

**7. Recuperación y evaluación.** TF-IDF con similitud coseno (gensim) y BM25 (`bm25s`, variante `lucene`, `k1 = 1.5`, `b = 0.75`). La evaluación es a nivel de documento, sobre los 10 primeros resultados.

| Método | Recall@5 | Recall@10 | MRR |
|---|---|---|---|
| TF-IDF | 0,710 | 0,797 | 0,597 |
| BM25 | 0,928 | 0,957 | 0,809 |

## Estructura
```
data/
  dataset.csv              # CSV original (no se sube)
  processed/chunks.jsonl   # colección de trabajo (se sube)
  processed/chroma_db/     # base de datos vectorial (no se sube: se regenera con index_dense.py)
  queries_candidates.jsonl # consultas generadas y revisadas (se sube)
  eval/                    # Hito 2: preguntas sin respuesta, en inglés y ambiguas
results/                   # resultados que justifican decisiones
  retrieval/               # Hito 2: tabla única de recuperación
  generation/              # Hito 2: respuestas, juez, etiquetas manuales, errores y caché del LLM
src/                       # scripts del pipeline
notebooks/Milestone_1.ipynb # todo el Hito 1 paso a paso, ejecutado
notebooks/Milestone_2.ipynb # todo el Hito 2 paso a paso
queries.jsonl              # consultas de prueba (entregable; congelado)
MILESTONE_1.md             # entregable del Hito 1
MILESTONE_2.md             # entregable del Hito 2
```
