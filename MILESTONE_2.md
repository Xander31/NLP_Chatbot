# Hito 2: sistema RAG

Chatbot de recetas en español que responde citando sus fuentes. Notebook: [`notebooks/Milestone_2.ipynb`](notebooks/Milestone_2.ipynb). Usamos las mismas 69 consultas del Hito 1 ([`queries.jsonl`](queries.jsonl), sin cambios).

**Integrantes:** Alvaro Espinoza (100594482), Oscar Ortega (100499678), Sergio Minguez (100602888), Daniel Martin (100601511).

## Decisiones
- **Colección.** Siguiendo la corrección del Hito 1, ya no descartamos las 1.905 recetas de más de 400 palabras: las partimos en trozos de 300 palabras con un 15 % de solape. Quedan 19.410 recetas y 21.742 fragmentos. Los `doc_id` del Hito 1 no cambian, y recalculamos el baseline.
- **Embeddings.** `BAAI/bge-m3` con un máximo de 1.024 tokens. Los fragmentos tienen una mediana de 354 tokens y un máximo de 779, así que no se trunca ninguno. Con `multilingual-e5-base` (512 tokens) se truncaría el 10,9 %.
- **Recuperación.** Chroma con similitud coseno. La búsqueda híbrida junta BM25 y bge-m3 con RRF (k = 60), y el re-ranking usa `bge-reranker-v2-m3` sobre las 20 primeras. Al LLM le pasamos **4 recetas**.
- **LLM y prompt.** `qwen3:8b` (servidor UC3M) con temperatura 0. Las recetas van entre `<recetas>` con su `[doc_id]`. El prompt pide usar solo el contexto, citar, no estimar datos que la receta no da, usar una frase fija cuando no sabe y responder en el idioma de la pregunta.

## Recuperación (nivel de documento, 69 consultas)
| Método | R@4 | R@10 | MRR@10 | Ambiguas: Hit@10 / MRR |
|---|---|---|---|---|
| TF-IDF (Hito 1) / TF-IDF `ltc` | 0,681 / 0,725 | 0,768 / 0,768 | 0,583 / 0,633 | 0,741 / 0,522 (`ltc`: 0,778 / 0,519) |
| BM25 (Hito 1) | 0,841 | 0,928 | 0,778 | 0,889 / 0,662 |
| Densa bge-m3 (e5-base) | 0,855 (0,841) | 0,899 (0,884) | 0,777 (0,769) | 0,963 / 0,719 |
| Híbrida RRF | 0,884 | 0,942 | 0,820 | 1,0 / 0,831 |
| **Híbrida + re-ranking** | **0,971** | **0,986** | **0,926** | **1,0 / 0,878** |

La búsqueda densa sola no le gana a BM25 en las 69 consultas, que comparten el 68 % de sus lemas con su receta. Sí le gana en las 27 **consultas ambiguas** que recuperamos (sugerencia 1 de la corrección), cada una con varias recetas correctas (4,3 de media), elegidas entre las 10 primeras de BM25, la densa y el re-ranking. Con re-ranking, la receta correcta llega al LLM en 67 de las 69 consultas, con un costo de 0,5 s más por consulta. En inglés (15 consultas), el R@10 sube de 0,13 con BM25 a 0,53.

## Requisitos funcionales (104 preguntas)
| Requisito | Resultado |
|---|---|
| Citas (69) | 100 % citan, siempre recetas recuperadas; 94,2 % citan la receta de origen |
| Abstención | 20/20 preguntas sin respuesta (10 ajenas a la cocina, 10 platos que no están). En las 69 con respuesta: 1 abstención total (q042) y 2 parciales |
| Idioma | 100 % (15 en inglés, 89 en español) |
| Fidelidad / relevancia | **66,7 %** / 100 % (30 respuestas etiquetadas a mano) |
| Cobertura documental / tiempo | 98,6 % / mediana 2,2 s, p90 6,0 s |

**LLM como juez.** Etiquetamos las 30 respuestas antes de ver los veredictos. `llama3.1:8b` coincide con nosotros en 8/30 (κ = −0,22) y `qwen3:8b` en 20/30 (κ = 0,29), aunque este último se juzga a sí mismo. Por eso reportamos la fidelidad de nuestra etiqueta manual.

## Errores y ejemplos
De las 69 consultas hay 63 aciertos, 2 fallos de recuperación y 4 de generación.
- **Fallo de recuperación (q042).** *«busco una pasta cremosa con setas y pimentón ahumado…»* → «No tengo información sobre esta receta específica… La receta más cercana es la de "Pasta cremosa con aceitunas" [doc_00572]». La receta buena (doc_09607) dice «champiñones» y «nata», no «setas» ni «cremosa», así que no entró en las 4 del contexto. El modelo hizo bien en no inventar; el problema está en la búsqueda.
- **Fallo de generación (q087).** *«busco un guiso vegetariano casero con lentejas amarillas y arroz que quede cremoso»* → «La receta [doc_08082] menciona lentejas amarillas con arroz, pero no describe un guiso cremoso… no tengo información sobre esta combinación». La receta correcta estaba primera en el contexto, pero el modelo se quedó en que no decía «cremoso» y no respondió. Aplica la regla de no inventar demasiado al pie de la letra.
- q073 falla igual que q087, y q029 y q061 citan otra receta parecida en lugar de la correcta. En inglés, los 7 fallos son de recuperación. En las 10 respuestas no fieles, el modelo agrega comentarios propios («ideal para una fiesta»), dice que falta un dato que sí está o cambia cantidades.
- Cambiamos 4 preguntas «sin respuesta» que sí tenían receta en la colección ampliada (borsch, pierogi, khachapuri, pastéis de nata). El índice HNSW no se reconstruye igual cada vez, así que el notebook reutiliza los índices (`REBUILD = False`).
- **Revisión manual del Hito 1 (sugerencia 4):** los cuatro integrantes revisamos a mano las 100 consultas candidatas (q001–q100): las 69 que quedaron en `queries.jsonl` y las 31 descartadas.

## Conclusiones
- Nos quedamos con la búsqueda híbrida con re-ranking: es la mejor en todas las métricas y el medio segundo extra vale la pena.
- Los embeddings solos no superan a BM25 en nuestras consultas, porque repiten muchas palabras de la receta. Donde sí ayudan es en las preguntas en inglés y en las ambiguas.
- Citar, abstenerse y responder en el idioma correcto funcionan casi siempre. El punto débil es la fidelidad (66,7 %): el modelo a veces agrega frases que no están en la receta o es tan estricto que no responde.
- La mayoría de los errores (4 de 6) vienen de la generación, no de la búsqueda. Además, un juez de 8B no es confiable: coincidió poco con nosotros.

## Siguiente paso
Para el proyecto final añadiremos la extensión de **sugerir temas relacionados**: después de responder, el chatbot propondrá temas o preguntas parecidas (por ejemplo, otras recetas de arroces o postres sin horno). Lo haremos con modelado de tópicos: LDA de gensim sobre los lemas del preprocesado, comparado con BERTopic sobre los embeddings de bge-m3. Lo evaluaremos con la coherencia de los tópicos (c_v) y revisando a mano si las sugerencias tienen sentido en una muestra de preguntas. También ajustaremos el prompt para que no agregue comentarios propios, permitiremos respuestas del tipo «la más cercana es…» y probaremos expansión de consulta para sinónimos como setas/champiñones (q042).

## Cómo reproducir
Desde la raíz del repo, con el entorno activado (instalación en el README):
```bash
python src/download.py
python src/build_collection.py
python src/preprocess.py --n-process 4
python src/index_dense.py --model bge-m3      # y --model e5-base; usa la GPU si la hay
python src/evaluate.py                        # tabla de recuperación (--sparse-only: solo TF-IDF y BM25)
python src/eval_generation.py                 # necesita UC3M_LLM_KEY; reutiliza results/generation/llm_cache.jsonl
```
Para hacer una pregunta suelta al chatbot: `python src/rag.py "pregunta"`.

## Uso de herramientas de IA generativa
- **Claude:** lo usamos para hacer brainstorming, resolver dudas sobre definiciones, como asistente de código, para corregir errores de ortografía y como consultor ante dudas puntuales.
- **qwen3:8b y llama3.1:8b (UC3M):** generador del chatbot y jueces de la evaluación.
