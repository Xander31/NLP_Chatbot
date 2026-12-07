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

## Errores
De las 69 consultas: 63 aciertos, 2 fallos de recuperación y 4 de generación.
- **Recuperación:** q042 («setas», «cremosa») frente a una receta con «champiñones» y «nata». El sistema se abstiene correctamente. En inglés, los 7 fallos son de recuperación.
- **Generación:** cita otra receta casi igual (q061, dos arepas) o termina con «No tengo información» aunque la receta encaja (q073, q087).
- **Fidelidad (10/30):** añade conocimiento general («ideal para una fiesta», 5), dice que la receta «no especifica» un dato que sí da (3; efecto de la regla contra inventar) o cambia cantidades (2).
- **Conjuntos de prueba:** 4 preguntas «sin respuesta» tenían receta en la colección ampliada (borsch, pierogi, khachapuri, pastéis de nata). Se cambiaron tras verlo. El prompt se ajustó tras una prueba piloto con 15 de las preguntas (idioma, datos inventados). Reconstruir el índice HNSW no es del todo determinista: al regenerarlo cambió el contexto de 3 de las 104 preguntas (las 2 etiquetadas se revisaron de nuevo) y e5 varió hasta 0,015 en R@10. El notebook reutiliza ahora los índices (`REBUILD = False`).
- Revisión manual del Hito 1 (sugerencia 4): ⟨el grupo indica cuántas consultas y cuáles revisó a mano⟩.

## Cómo reproducir
`download.py` → `build_collection.py` → `preprocess.py` → `index_dense.py --model bge-m3` (y `e5-base`) → `evaluate.py` → `eval_generation.py` (necesita `UC3M_LLM_KEY`; las llamadas se guardan en caché). Más detalle en el README.

## Siguiente paso  falta
⟨El grupo indica la extensión del Hito 3 (modelado de tópicos o LoRA) y su objetivo.⟩ Además: prohibir en el prompt los comentarios generales, permitir respuestas «la más cercana es…» en lugar de abstención total y expansión de consulta para sinónimos (q042).

## Uso de herramientas de IA generativa
- **Claude:** como ayuda para planificación, código, propuesta de las preguntas de abstención y en inglés, y redacción de este documento. El grupo revisó: la ejecución del código, revisión de resultados, etiquetado manual de las 30 respuestas y de las 584 candidatas… *por si quereis añadir algo más*⟩
- **qwen3:8b y llama3.1:8b (UC3M):** generador y jueces.
