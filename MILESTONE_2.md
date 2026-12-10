# Hito 2: sistema RAG

Chatbot de recetas en español que responde citando sus fuentes. Notebook: [`notebooks/Milestone_2.ipynb`](notebooks/Milestone_2.ipynb). Mismas 69 consultas que en el Hito 1 ([`queries.jsonl`](queries.jsonl), sin cambios).

**Integrantes:** Alvaro Espinoza (100594482), Oscar Ortega (100499678), Sergio Minguez (100602888), Daniel Martin (100601511).

## Decisiones
- **Colección.** Siguiendo la corrección del Hito 1, las 1.905 recetas de más de 400 palabras se trocean (300 palabras, 15 % de solape) en vez de descartarse. Quedan 19.410 recetas y 21.742 fragmentos. Los `doc_id` del Hito 1 no cambian (comprobado con SHA-256) y el baseline se recalcula.
- **Embeddings.** `BAAI/bge-m3`, con la longitud máxima fijada en 1.024 tokens. Los fragmentos tienen una mediana de 354 tokens y un máximo de 779, así que no se trunca ninguno. `multilingual-e5-base` (512) truncaría el 10,9 %. Pico de VRAM: 2,6 GB (RTX 5060, fp16).
- **Base vectorial y recuperación.** Chroma con coseno (top-10 igual en un 98,8 % a la búsqueda exacta). Se recuperan 100 fragmentos y se pasa a documentos. La híbrida combina BM25 y bge-m3 con RRF (k = 60), y el re-ranking aplica `bge-reranker-v2-m3` (multilingüe) al top-20. El LLM recibe **4 recetas**.
- **LLM y prompt.** `qwen3:8b` (UC3M), con temperatura 0. Reglas en el mensaje de sistema; recetas entre `<recetas>` con su `[doc_id]`. Se exige usar solo el contexto, citar, no estimar datos que la receta no da, usar una frase fija de abstención y responder en el idioma detectado en la pregunta.

## Recuperación (nivel de documento)
| Método | R@4 | R@10 | MRR@10 | Ambiguas: Hit@10 / MRR |
|---|---|---|---|---|
| TF-IDF (Hito 1) / TF-IDF `ltc` | 0,681 / 0,725 | 0,768 / 0,768 | 0,583 / 0,633 | 0,741 / 0,522 (`ltc`: 0,778 / 0,519) |
| BM25 (Hito 1) | 0,841 | 0,928 | 0,778 | 0,889 / 0,662 |
| Densa bge-m3 (e5-base) | 0,855 (0,841) | 0,899 (0,884) | 0,777 (0,769) | 0,963 / 0,719 |
| Híbrida RRF | 0,884 | 0,942 | 0,820 | 1,0 / 0,831 |
| **Híbrida + re-ranking** | **0,971** | **0,986** | **0,926** | **1,0 / 0,878** |

La densa sola no supera a BM25 en las 69 consultas, que comparten el 68 % de sus lemas con su receta. Sí lo supera en las 27 **consultas ambiguas** recuperadas: el grupo revisó a mano 584 candidatas obtenidas por *pooling* y encontró 4,3 recetas correctas por consulta (sugerencia 1 de la corrección). Con re-ranking, el LLM recibe la receta correcta en 67/69 consultas, a cambio de unos 0,5 s por consulta. Se recuperan q018 y q077, que fallaban en el Hito 1. En inglés (15 consultas), el R@10 sube de 0,13 (BM25) a 0,53.

## Requisitos funcionales (104 preguntas)
| Requisito | Resultado |
|---|---|
| Citas (69) | 100 % citan, siempre recetas recuperadas; 94,2 % citan la receta de origen |
| Abstención | 20/20 preguntas sin respuesta (10 ajenas a la cocina, 10 platos ausentes). En las 69 con respuesta: 1 total (q042) y 2 parciales |
| Idioma | 100 % (15 en inglés, 89 en español) |
| Fidelidad / relevancia | **66,7 %** / 100 % (30 respuestas etiquetadas a mano) |
| Cobertura documental | 98,6 % |
| Tiempo | mediana 2,2 s, p90 6,0 s (recuperación 0,58 s) |

**LLM como juez.** El grupo etiquetó las 30 respuestas antes de ver los veredictos. `llama3.1:8b` coincide en 8/30 (κ = −0,22) y marca como no respaldados ingredientes literales de la receta. `qwen3:8b` coincide en 20/30 (κ = 0,29), pero se juzga a sí mismo. Reportamos la fidelidad manual.

## Ejemplos de respuestas
Salidas reales de [`results/generation/answers.jsonl`](results/generation/answers.jsonl), recortadas con «…».
- **Acierto (q005).** *tortilla babosa de criadillas, sesos y vino blanco* → «La tortilla babosa de criadillas, sesos y vino blanco se prepara batiendo los huevos y mezclándolos con los sesos, criadillas y el tuétano [doc_07315]. El vino blanco se utiliza en la cocción de los sesos y criadillas [doc_07315]. …»
- **En inglés (en_q023).** *How do I make the orange, ginger and persimmon detox juice if it turns out too thick?* → «If the orange, ginger, and persimmon detox juice turns out too thick, add a little water [doc_05232].» Responde en inglés a partir de una receta en español.
- **Abstención (a11, plato ausente).** *¿Cómo se prepara el haggis escocés?* → «No tengo información sobre esto en las recetas disponibles.»
- **Fallo de fidelidad (q027).** *¿Qué guiso puedo hacer con ternera, panceta, pasas y oporto para un plato dulce-salado?* → «Puedes hacer el original Ragou de ternera [doc_05095], que incluye ternera, panceta, pasas y oporto. La receta combina sabores dulces y salados. No especifica un tiempo exacto de cocción. …» Añade una valoración que no está en la receta y dice que no hay tiempo, cuando la receta indica 1 h más 30 min.
- **Cita errónea (q061).** *arepa venezolana rellena de queso hecha en plancha* → «La arepa venezolana rellena de queso se cocina en plancha según la receta [doc_00059]. …» Cita «Arepas Rellenas de Queso», aunque la receta correcta (doc_02340) era la primera del contexto.

## Errores
De las 69 consultas: 63 aciertos, 2 fallos de recuperación y 4 de generación.
- **Recuperación:** q042 («setas», «cremosa») frente a una receta con «champiñones» y «nata». El sistema se abstiene correctamente. En inglés, los 7 fallos son de recuperación.
- **Generación:** cita otra receta casi igual (q061, dos arepas) o termina con «No tengo información» aunque la receta encaja (q073, q087).
- **Fidelidad (10/30):** añade conocimiento general («ideal para una fiesta», 5), dice que la receta «no especifica» un dato que sí da (3; efecto de la regla contra inventar) o cambia cantidades (2).
- **Conjuntos de prueba:** 4 preguntas «sin respuesta» tenían receta en la colección ampliada (borsch, pierogi, khachapuri, pastéis de nata). Se cambiaron tras verlo. El prompt se ajustó tras una prueba piloto con 15 de las preguntas (idioma, datos inventados). Reconstruir el índice HNSW no es del todo determinista: al regenerarlo cambió el contexto de 3 de las 104 preguntas (las 2 etiquetadas se revisaron de nuevo) y e5 varió hasta 0,015 en R@10. El notebook reutiliza ahora los índices (`REBUILD = False`).
- Revisión manual del Hito 1 (sugerencia 4): ⟨el grupo indica cuántas consultas y cuáles revisó a mano⟩.

## Cómo reproducir
Desde la raíz del repo, con el entorno activado (instalación en el README):
```bash
python src/download.py
python src/build_collection.py
python src/preprocess.py --n-process 4
python src/index_dense.py --model bge-m3
python src/index_dense.py --model e5-base
python src/evaluate.py
python src/eval_generation.py
```
`index_dense.py` usa la GPU si la hay. Sin índices densos, `evaluate.py --sparse-only` calcula solo TF-IDF y BM25. `eval_generation.py` necesita la variable `UC3M_LLM_KEY` y reutiliza las respuestas guardadas en `results/generation/llm_cache.jsonl`. Para hacer una pregunta suelta al chatbot: `python src/rag.py "pregunta"`.

## Siguiente paso
**Hito 3: sugerir temas relacionados.** Después de responder, el chatbot propondrá temas o preguntas parecidas («otras recetas de arroces», «postres sin horno») a partir de un modelo de tópicos. Usaremos LDA con gensim sobre `tokens.jsonl` y el diccionario del preprocesado, y lo compararemos con BERTopic sobre los embeddings de bge-m3. Lo evaluaremos con la coherencia de los tópicos (c_v) y revisando a mano si las sugerencias tienen sentido en una muestra de preguntas. Además, para el sistema actual: prohibir en el prompt los comentarios generales, permitir respuestas «la más cercana es…» en lugar de la abstención total y expandir las consultas con sinónimos (q042).

## Uso de herramientas de IA generativa
- **Claude:** como ayuda para planificación, código, propuesta de las preguntas de abstención y en inglés, y redacción de este documento. También buscó recetas competidoras para la revisión manual de las consultas del Hito 1; la decisión sobre cada consulta fue del grupo. El grupo revisó la ejecución del código y los resultados, y etiquetó a mano las 30 respuestas y las 584 candidatas.
- **qwen3:8b y llama3.1:8b (UC3M):** generador y jueces.
