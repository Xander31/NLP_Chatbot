"""Recuperación: TF-IDF, BM25 (Hito 1) y densa, híbrida y con re-ranking (Hito 2).

Quinto paso del pipeline.

Hito 1 — secciones 4.2 y 4.3 de Text_Vectorization_I_students.ipynb:
  - TF-IDF: gensim (Dictionary -> TfidfModel -> SparseMatrixSimilarity). Los
    vectores tienen norma 1, así que la similitud coseno es un producto escalar.
    Hito 2 (sugerencia 3 de la corrección): variante con frecuencia logarítmica,
    TfidfModel(corpus_bow, smartirs="ltc"), que satura las repeticiones como BM25.
  - BM25: librería bm25s, variante "lucene", con k1 = 1.5 y b = 0.75.

Hito 2 — RAG_and_DSPy_students.ipynb S2.3–2.7 y 20261203_Prompting_RAG.pdf:
  - Densa: bi-encoder de sentence-transformers con vectores normalizados y Chroma
    con distancia coseno (diapositivas 21–27/38; notebook S2.3–2.4). El índice lo
    construye src/index_dense.py.
  - Híbrida: Reciprocal Rank Fusion, k = 60, sobre los 50 primeros de BM25 y de la
    densa (diapositivas 28–29/38; notebook S2.5).
  - Re-ranking: cross-encoder multilingüe BAAI/bge-reranker-v2-m3 sobre los 20
    primeros de la híbrida (diapositiva 30/38; notebook S2.6). El del notebook
    (ms-marco-MiniLM) solo entiende inglés y nuestras recetas están en español.

Todo se recupera a nivel de FRAGMENTO (filas de chunks.jsonl) y se pasa a nivel
de DOCUMENTO con to_documents(): se recuperan 100 fragmentos y cada documento
toma la posición de su mejor fragmento (Prompting_RAG_part2.pdf, 4/19; notebook
S2.7). Así se evalúan todas las variantes con el mismo procedimiento.

GPU (RTX 5060, 8 GB): el dispositivo se elige con get_device(), que usa CUDA si
está disponible (nunca la gráfica integrada Intel). En GPU los modelos se cargan
en fp16 (la mitad de memoria): bge-m3 ≈ 1,1 GB y el reranker ≈ 1,1 GB.

Uso (desde la raíz del repo):
    python src/retrieval.py "tortilla de bacalao con guindilla"
"""
import json
import sys

import bm25s
import numpy as np
from gensim.models import TfidfModel
from gensim.similarities import SparseMatrixSimilarity

# preprocess.py está en la misma carpeta (src/)
from preprocess import (CHUNKS_PATH, PROCESSED, load_pipeline, load_tokens,
                        preprocess_queries)

# --- Parámetros ---------------------------------------------------------------
BM25_K1 = 1.5          # los del notebook de clase (no se ajustan sobre las consultas de test)
BM25_B = 0.75

N_CHUNKS = 100         # fragmentos recuperados antes de pasar a documentos (part2.pdf, 4/19)
RRF_K = 60             # constante de Reciprocal Rank Fusion (Prompting_RAG.pdf, 28–29/38)
RRF_DEPTH = 50         # top-50 de cada método antes de fusionar (diapositiva 28/38)
RERANK_TOP = 20        # candidatos que reordena el cross-encoder (notebook S2.6: top-20)
K_CONTEXT = 4          # recetas que se pasan al LLM (Prompting_RAG.pdf 30/38: "top-3/5")

# Modelos de embeddings (Prompting_RAG.pdf, 22/38). batch_size pensado para 8 GB de VRAM.
EMB_MODELS = {
    "bge-m3": {"name": "BAAI/bge-m3", "query_prefix": "", "passage_prefix": "",
               "max_seq_length": 1024, "batch_size": 16},
    "e5-base": {"name": "intfloat/multilingual-e5-base", "query_prefix": "query: ",
                "passage_prefix": "passage: ", "max_seq_length": 512, "batch_size": 64},
}
DEFAULT_EMB = "bge-m3"
RERANKER_NAME = "BAAI/bge-reranker-v2-m3"
RERANKER_MAX_LENGTH = 1024
RERANKER_BATCH = 16

CHROMA_PATH = PROCESSED / "chroma_db"   # dentro de data/processed/, que no se versiona


# --- Utilidades ----------------------------------------------------------------
def get_device():
    """CUDA si hay una GPU NVIDIA; si no, CPU (nunca la gráfica integrada)."""
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} "
              f"(capacidad {torch.cuda.get_device_capability(0)})")
    else:
        print("AVISO: no se detecta CUDA; se usará la CPU (mucho más lento). "
              "Revisad la instalación de PyTorch con CUDA 12.8 (README).")
    return device


def free_gpu():
    """Libera la caché de la GPU tras borrar un modelo (del modelo; free_gpu())."""
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def gpu_memory():
    """Pico de memoria de la GPU reservada por PyTorch, en GB (para el informe)."""
    import torch
    if not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated() / 1024**3, 2)


def load_chunks():
    """Lee chunks.jsonl: una lista con un diccionario por fragmento."""
    with open(CHUNKS_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def to_documents(rows, chunks, k=10):
    """Pasa de una lista de fragmentos a una lista de documentos.

    La lista de fragmentos ya viene ordenada de mejor a peor, así que la
    primera vez que aparece un documento es con su mejor fragmento. Las
    siguientes apariciones del mismo documento se descartan."""
    doc_ids, seen = [], set()
    for row in rows:
        doc_id = chunks[row]["doc_id"]
        if doc_id not in seen:
            seen.add(doc_id)
            doc_ids.append(doc_id)
    return doc_ids[:k]


# --- Hito 1: TF-IDF y BM25 -----------------------------------------------------
def build_tfidf(corpus, D, smartirs=None):
    """Crea el modelo TF-IDF y el índice de similitud a partir de los tokens.
    smartirs=None: el de gensim por defecto (frecuencia bruta, Hito 1).
    smartirs="ltc": frecuencia logarítmica, IDF y coseno (sugerencia del profesor)."""
    corpus_bow = [D.doc2bow(doc) for doc in corpus]
    tfidf = TfidfModel(corpus_bow, smartirs=smartirs) if smartirs else TfidfModel(corpus_bow)
    index = SparseMatrixSimilarity(tfidf[corpus_bow], num_features=len(D))
    return tfidf, index


def build_bm25(corpus, k1=BM25_K1, b=BM25_B):
    """Crea el índice BM25 a partir de los tokens."""
    bm25 = bm25s.BM25(k1=k1, b=b)
    bm25.index(corpus, show_progress=False)
    return bm25


def retrieve_tfidf(tokens, D, tfidf, index, k=N_CHUNKS):
    """Posiciones (filas de chunks.jsonl) de los k fragmentos más parecidos."""
    query_tfidf = tfidf[D.doc2bow(tokens)]   # mismo diccionario y mismos pesos IDF
    sims = index[query_tfidf]                # similitud coseno con cada fragmento
    return np.argsort(-sims, kind="stable")[:k].tolist()


def retrieve_bm25(tokens, bm25, k=N_CHUNKS):
    """Posiciones (filas de chunks.jsonl) de los k fragmentos con más puntuación."""
    if not tokens:                           # consulta vacía tras el preprocesado
        return []
    rows, scores = bm25.retrieve([tokens], k=k, show_progress=False)
    return rows[0].tolist()


# --- Hito 2: recuperación densa ------------------------------------------------
def load_encoder(emb_key=DEFAULT_EMB, device=None):
    """Bi-encoder de sentence-transformers en fp16 sobre la GPU."""
    from sentence_transformers import SentenceTransformer
    cfg = EMB_MODELS[emb_key]
    device = device or get_device()
    model = SentenceTransformer(cfg["name"], device=str(device))
    model.max_seq_length = cfg["max_seq_length"]
    if device.type == "cuda":
        model.half()                         # fp16: la mitad de VRAM, misma calidad en inferencia
    return model


def encode_queries(model, queries, emb_key=DEFAULT_EMB):
    """Vectores normalizados de las consultas, con el prefijo del modelo si lo
    necesita (e5: "query: ", Prompting_RAG.pdf 22/38)."""
    cfg = EMB_MODELS[emb_key]
    texts = [cfg["query_prefix"] + q for q in queries]
    return model.encode(texts, batch_size=cfg["batch_size"], normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


def collection_name(emb_key):
    return f"recetas_{emb_key}"


def get_collection(emb_key=DEFAULT_EMB):
    """Colección persistente de Chroma con distancia coseno (diapositiva 27/38)."""
    import chromadb
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    return client.get_collection(collection_name(emb_key))


def retrieve_dense(query_emb, collection, row_of, k=N_CHUNKS):
    """Filas de los k fragmentos más cercanos según Chroma (distancia = 1 - coseno).
    row_of: diccionario chunk_id -> fila de chunks.jsonl."""
    res = collection.query(query_embeddings=[np.asarray(query_emb).tolist()], n_results=k,
                           include=["distances"])
    return [row_of[cid] for cid in res["ids"][0]]


# --- Hito 2: búsqueda híbrida y re-ranking -------------------------------------
def rrf(rankings, k=RRF_K):
    """Reciprocal Rank Fusion: RRF(d) = sum_r 1 / (k + rank_r(d)).
    rankings: listas ordenadas (mejor primero). Devuelve la lista fusionada.
    Ejemplo de clase (diapositiva 29/38): rrf([[A,B,C],[C,A,D]]) -> [A, C, B, D]."""
    scores = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    # empate: se mantiene el orden de primera aparición (sorted es estable)
    return sorted(scores, key=lambda item: -scores[item])


def hybrid(bm25_rows, dense_rows, depth=RRF_DEPTH):
    """Fusión RRF de los `depth` primeros fragmentos de BM25 y de la densa."""
    return rrf([bm25_rows[:depth], dense_rows[:depth]])


def load_reranker(device=None):
    """Cross-encoder multilingüe en fp16 (Prompting_RAG.pdf 30/38)."""
    from sentence_transformers import CrossEncoder
    device = device or get_device()
    model = CrossEncoder(RERANKER_NAME, max_length=RERANKER_MAX_LENGTH, device=str(device))
    if device.type == "cuda":
        model.model.half()
    return model


def rerank(query, rows, chunks, reranker, top_n=RERANK_TOP):
    """Reordena los `top_n` primeros fragmentos con el cross-encoder, que lee
    consulta y receta juntas. Los demás se dejan detrás en su orden: el
    re-ranking no puede recuperar lo que la primera etapa no encontró (30/38).
    Devuelve (filas reordenadas, puntuaciones de las top_n en el nuevo orden)."""
    head, tail = list(rows[:top_n]), list(rows[top_n:])
    if not head:
        return list(rows), []
    scores = np.asarray(reranker.predict([(query, chunks[r]["text"]) for r in head],
                                         batch_size=RERANKER_BATCH, show_progress_bar=False),
                        dtype=np.float32)
    order = np.argsort(-scores, kind="stable")
    return [head[i] for i in order] + tail, [float(scores[i]) for i in order]


# --- Recuperador completo para el RAG (una consulta cada vez) ------------------
class Retriever:
    """Carga una vez todo lo necesario y busca con cualquier método.

    Métodos: "tfidf", "tfidf_ltc", "bm25", "dense", "hybrid", "hybrid_rerank".
    En la GPU caben a la vez el bi-encoder y el reranker (≈ 2,2 GB en fp16)."""

    METHODS = ("tfidf", "tfidf_ltc", "bm25", "dense", "hybrid", "hybrid_rerank")

    def __init__(self, emb_key=DEFAULT_EMB, dense=True, reranker=True, device=None):
        self.chunks = load_chunks()
        self.row_of = {c["chunk_id"]: i for i, c in enumerate(self.chunks)}
        chunk_ids, corpus = load_tokens()
        assert chunk_ids == [c["chunk_id"] for c in self.chunks], \
            "tokens.jsonl no está alineado con chunks.jsonl: volved a ejecutar preprocess.py"
        self.nlp, self.stopwords, self.phrase_model, self.D = load_pipeline()
        self.tfidf, self.tfidf_index = build_tfidf(corpus, self.D)
        self.tfidf_ltc, self.tfidf_ltc_index = build_tfidf(corpus, self.D, smartirs="ltc")
        self.bm25 = build_bm25(corpus)
        self.emb_key = emb_key
        self.encoder = self.collection = self.reranker = None
        if dense or reranker:
            device = device or get_device()
        if dense:
            self.encoder = load_encoder(emb_key, device)
            self.collection = get_collection(emb_key)
        if reranker:
            self.reranker = load_reranker(device)

    def tokens(self, query):
        return preprocess_queries([query], self.nlp, self.stopwords, self.phrase_model)[0]

    def search(self, query, method="hybrid_rerank", k=N_CHUNKS):
        """Filas de chunks.jsonl, de mejor a peor, y la puntuación del primero
        según el reranker (None si el método no lo usa)."""
        if method not in self.METHODS:
            raise ValueError(f"Método desconocido: {method}")
        toks = self.tokens(query) if method != "dense" else None
        if method == "tfidf":
            return retrieve_tfidf(toks, self.D, self.tfidf, self.tfidf_index, k), None
        if method == "tfidf_ltc":
            return retrieve_tfidf(toks, self.D, self.tfidf_ltc, self.tfidf_ltc_index, k), None
        if method == "bm25":
            return retrieve_bm25(toks, self.bm25, k), None
        q_emb = encode_queries(self.encoder, [query], self.emb_key)[0]
        dense_rows = retrieve_dense(q_emb, self.collection, self.row_of, k)
        if method == "dense":
            return dense_rows, None
        fused = hybrid(retrieve_bm25(toks, self.bm25, k), dense_rows)
        if method == "hybrid":
            return fused, None
        rows, scores = rerank(query, fused, self.chunks, self.reranker)
        return rows, (scores[0] if scores else None)

    def context(self, query, k_docs=4, method="hybrid_rerank"):
        """Los fragmentos que se pasan al LLM: el mejor fragmento de cada uno de
        los k_docs primeros documentos, con su doc_id y título para citarlo.
        Devuelve (hits, puntuación del primero según el reranker o None)."""
        rows, top_score = self.search(query, method)
        hits, seen = [], set()
        for r in rows:
            c = self.chunks[r]
            if c["doc_id"] in seen:
                continue
            seen.add(c["doc_id"])
            hits.append({"doc_id": c["doc_id"], "chunk_id": c["chunk_id"],
                         "title": c["title"], "text": c["text"]})
            if len(hits) == k_docs:
                break
        return hits, top_score


def main():
    if len(sys.argv) < 2:
        sys.exit('Uso: python src/retrieval.py "tu consulta"')
    query = " ".join(sys.argv[1:])
    retriever = Retriever()
    titles = {c["doc_id"]: c["title"] for c in retriever.chunks}
    print("Consulta:", query)
    print("Tokens:  ", retriever.tokens(query))
    for method in Retriever.METHODS:
        rows, _ = retriever.search(query, method)
        print(f"\n{method}")
        for rank, doc_id in enumerate(to_documents(rows, retriever.chunks, k=5), 1):
            print(f"  {rank}. [{doc_id}] {titles[doc_id]}")


if __name__ == "__main__":
    main()
