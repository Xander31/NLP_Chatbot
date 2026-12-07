"""Evaluación de la recuperación: una sola tabla con todas las variantes (Hito 2, Fase 3).

Sexto paso del pipeline. Amplía la evaluación del Hito 1 (Text_Vectorization_I,
S4.4) con las variantes del Hito 2 (RAG_and_DSPy_students.ipynb S2.1–2.7):

  TF-IDF (Hito 1) | TF-IDF ltc | BM25 (Hito 1) | Densa e5-base | Densa bge-m3 |
  Híbrida RRF (BM25 + bge-m3) | Híbrida + re-ranking

Mismo procedimiento para todas (indicaciones del Hito 2; part2.pdf 4/19):
  1. Se recuperan 100 fragmentos.
  2. Cada documento toma la posición de su mejor fragmento y se quitan los
     repetidos (retrieval.to_documents).
  3. Sobre los 10 primeros documentos: Recall@1, Recall@4 (las K recetas que
     recibe el LLM, part2.pdf 4/19), Recall@5, Recall@10 y MRR@10.

Además (sugerencias de la corrección del Hito 1 y part2.pdf 17/19):
  - Resultados por tipo de consulta y por solape de lemas consulta-receta, para
    ver si la ventaja de BM25 viene de las consultas que copian palabras.
  - Consultas en inglés (data/eval/english.jsonl): misma receta relevante.
  - Consultas ambiguas recuperadas con varios relevant_ids
    (data/eval/queries_multi.jsonl, si el grupo ya las ha validado): Hit@K.
  - Puntuación del reranker del primer resultado para las consultas de prueba y
    para las preguntas sin respuesta (data/eval/abstention.jsonl), para estudiar
    un umbral de abstención (Prompting_RAG.pdf 32/38).

queries.jsonl NO se modifica (part2.pdf 17/19, lección 1: "Freeze your queries").

GPU (8 GB): los modelos se cargan de uno en uno (e5, bge-m3, reranker) y se
liberan al terminar, así que el pico de VRAM es el del mayor (≈ 2–4 GB).

Uso (desde la raíz del repo):
    python src/evaluate.py                 # todas las variantes (necesita los índices densos)
    python src/evaluate.py --sparse-only   # solo TF-IDF y BM25, sin GPU (Fase 1)

Salidas en results/retrieval/: table.csv, per_query.csv, by_type.csv,
by_overlap.csv, english.csv, multi.csv, top_scores.csv y summary.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from preprocess import load_pipeline, load_tokens, preprocess_queries
from retrieval import (CHROMA_PATH, DEFAULT_EMB, EMB_MODELS, K_CONTEXT, N_CHUNKS,
                       build_bm25, build_tfidf, collection_name, encode_queries, free_gpu,
                       get_device, gpu_memory, hybrid, load_chunks, load_encoder,
                       load_reranker, rerank, retrieve_bm25, retrieve_dense, retrieve_tfidf,
                       to_documents)

ROOT = Path(__file__).resolve().parents[1]
QUERIES_PATH = ROOT / "queries.jsonl"
CANDIDATES_PATH = ROOT / "data" / "queries_candidates.jsonl"   # tiene lemma_overlap por consulta
EVAL_DIR = ROOT / "data" / "eval"
OUT = ROOT / "results" / "retrieval"

K_MAX = 10
KS = (1, K_CONTEXT, 5, 10)
M1_FAILED = ["q018", "q042", "q077"]   # fallaban con TF-IDF y BM25 en el Hito 1

LABELS = {
    "tfidf": "TF-IDF (tf bruta, Hito 1)",
    "tfidf_ltc": "TF-IDF ltc",
    "bm25": "BM25 (Hito 1)",
    "dense_e5-base": "Densa e5-base",
    "dense_bge-m3": "Densa bge-m3",
    "hybrid": "Híbrida RRF (BM25 + densa)",
    "hybrid_rerank": "Híbrida + re-ranking",
}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def rank_of_relevant(ranking, rel):
    """Posición del primer documento relevante (None si no está en la lista)."""
    for rank, doc_id in enumerate(ranking, 1):
        if doc_id in rel:
            return rank
    return None


def metrics(rankings, relevant, ks=KS):
    """Recall@K (fracción de relevantes en el top-K), Hit@K (al menos uno) y MRR@10.
    Con un solo documento relevante por consulta, Recall@K = Hit@K."""
    res = {}
    for k in ks:
        res[f"Recall@{k}"] = float(np.mean([len(set(r[:k]) & rel) / len(rel)
                                            for r, rel in zip(rankings, relevant)]))
        res[f"Hit@{k}"] = float(np.mean([bool(set(r[:k]) & rel)
                                         for r, rel in zip(rankings, relevant)]))
    rr = [1 / rank if (rank := rank_of_relevant(r, rel)) else 0.0
          for r, rel in zip(rankings, relevant)]
    res["MRR@10"] = float(np.mean(rr))
    return res


def available_dense():
    """Modelos con índice en Chroma (construido con src/index_dense.py)."""
    if not CHROMA_PATH.exists():
        return []
    import chromadb
    names = {c.name for c in chromadb.PersistentClient(path=str(CHROMA_PATH)).list_collections()}
    return [k for k in EMB_MODELS if collection_name(k) in names]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sparse-only", action="store_true",
                        help="evaluar solo TF-IDF y BM25 (no necesita GPU ni índices densos)")
    args = parser.parse_args()

    # --- Colección e índices dispersos (Hito 1) ---
    chunks = load_chunks()
    row_of = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    chunk_ids, corpus = load_tokens()
    assert chunk_ids == [c["chunk_id"] for c in chunks], "tokens.jsonl desalineado: ejecutad preprocess.py"
    nlp, stopwords, phrase_model, D = load_pipeline()
    tfidf, index = build_tfidf(corpus, D)
    tfidf_ltc, index_ltc = build_tfidf(corpus, D, smartirs="ltc")
    bm25 = build_bm25(corpus)
    n_docs = len({c["doc_id"] for c in chunks})
    print(f"{len(chunks):,} fragmentos de {n_docs:,} recetas")

    # --- Conjuntos de consultas ---
    sets = {"main": read_jsonl(QUERIES_PATH)}
    for name, fname in [("english", "english.jsonl"), ("multi", "queries_multi.jsonl"),
                        ("abstention", "abstention.jsonl")]:
        if (EVAL_DIR / fname).exists():
            sets[name] = read_jsonl(EVAL_DIR / fname)
    if "multi" not in sets:
        print("Aviso: no existe data/eval/queries_multi.jsonl (consultas ambiguas validadas); se omite.")
    print({k: len(v) for k, v in sets.items()})
    # Todas las consultas en una lista: se recupera una sola vez para todas
    all_q = [(name, q) for name, qs in sets.items() for q in qs]
    texts = [q["query"] for _, q in all_q]
    toks = preprocess_queries(texts, nlp, stopwords, phrase_model)

    rows = {}       # método -> lista de filas de fragmentos por consulta
    seconds = {}    # método -> segundos medios por consulta
    t0 = time.time()
    rows["tfidf"] = [retrieve_tfidf(t, D, tfidf, index, N_CHUNKS) for t in toks]
    seconds["tfidf"] = (time.time() - t0) / len(texts)
    t0 = time.time()
    rows["tfidf_ltc"] = [retrieve_tfidf(t, D, tfidf_ltc, index_ltc, N_CHUNKS) for t in toks]
    seconds["tfidf_ltc"] = (time.time() - t0) / len(texts)
    t0 = time.time()
    rows["bm25"] = [retrieve_bm25(t, bm25, N_CHUNKS) for t in toks]
    seconds["bm25"] = (time.time() - t0) / len(texts)

    top_scores = None
    peak_vram = None
    if not args.sparse_only:
        dense_keys = available_dense()
        if not dense_keys:
            raise SystemExit("No hay índices densos: ejecutad antes python src/index_dense.py")
        device = get_device()
        import chromadb
        client = chromadb.PersistentClient(path=str(CHROMA_PATH))
        # Un modelo cada vez en la GPU (8 GB)
        for key in sorted(dense_keys, key=lambda k: k != "e5-base"):
            model = load_encoder(key, device)
            col = client.get_collection(collection_name(key))
            t0 = time.time()
            q_emb = encode_queries(model, texts, key)
            rows[f"dense_{key}"] = [retrieve_dense(e, col, row_of, N_CHUNKS) for e in q_emb]
            seconds[f"dense_{key}"] = (time.time() - t0) / len(texts)
            del model
            free_gpu()
        main_dense = f"dense_{DEFAULT_EMB}" if f"dense_{DEFAULT_EMB}" in rows else f"dense_{dense_keys[0]}"
        print(f"Híbrida con {main_dense}")
        t0 = time.time()
        rows["hybrid"] = [hybrid(b, d) for b, d in zip(rows["bm25"], rows[main_dense])]
        seconds["hybrid"] = seconds["bm25"] + seconds[main_dense] + (time.time() - t0) / len(texts)
        reranker = load_reranker(device)
        t0 = time.time()
        reranked = [rerank(q, r, chunks, reranker) for q, r in zip(texts, rows["hybrid"])]
        seconds["hybrid_rerank"] = seconds["hybrid"] + (time.time() - t0) / len(texts)
        rows["hybrid_rerank"] = [r for r, _ in reranked]
        top_scores = [s[0] if s else None for _, s in reranked]
        peak_vram = gpu_memory()
        del reranker
        free_gpu()

    methods = [m for m in LABELS if m in rows]
    # Rankings de documentos (top-10) por método y conjunto
    doc_rank = {m: [to_documents(r, chunks, k=K_MAX) for r in rows[m]] for m in methods}
    idx = {name: [i for i, (n, _) in enumerate(all_q) if n == name] for name in sets}

    def table(name, single=True):
        rel = [set(sets[name][j]["relevant_ids"]) for j in range(len(sets[name]))]
        out = {}
        for m in methods:
            met = metrics([doc_rank[m][i] for i in idx[name]], rel)
            keep = [f"{'Recall' if single else 'Hit'}@{k}" for k in KS] + ["MRR@10"]
            out[LABELS[m]] = {k: met[k] for k in keep}
            if name == "main":
                out[LABELS[m]]["ms/consulta"] = round(seconds[m] * 1000, 1)
        return pd.DataFrame(out).T

    OUT.mkdir(parents=True, exist_ok=True)
    main_table = table("main")
    print(f"\n=== Recuperación, {len(sets['main'])} consultas de queries.jsonl (nivel de documento) ===")
    print(main_table.round(3).to_string())
    main_table.round(3).to_csv(OUT / "table.csv", encoding="utf-8")

    # --- Por consulta, tipo y solape ---
    overlap = {}
    if CANDIDATES_PATH.exists():
        overlap = {r["qid"]: r.get("lemma_overlap") for r in read_jsonl(CANDIDATES_PATH)}
    main_q = sets["main"]
    per_query = pd.DataFrame({
        "qid": [q["qid"] for q in main_q],
        "query_type": [q.get("query_type") for q in main_q],
        "lemma_overlap": [overlap.get(q["qid"]) for q in main_q],
        **{f"rank_{m}": pd.array([rank_of_relevant(doc_rank[m][i], set(main_q[j]["relevant_ids"]))
                                  for j, i in enumerate(idx["main"])], dtype="Int64") for m in methods},
        "query": [q["query"] for q in main_q],
    })
    per_query.to_csv(OUT / "per_query.csv", index=False, encoding="utf-8")

    found = per_query[[f"rank_{m}" for m in methods]].notna()
    found.columns = [LABELS[m] for m in methods]
    by_type = found.groupby(per_query["query_type"]).mean()
    by_type.insert(0, "consultas", per_query.groupby("query_type").size())
    print("\nRecall@10 por tipo de consulta")
    print(by_type.round(3).to_string())
    by_type.round(3).to_csv(OUT / "by_type.csv", encoding="utf-8")

    if per_query["lemma_overlap"].notna().any():
        bins = pd.cut(per_query["lemma_overlap"].astype(float), [0, 0.5, 0.8, 1.0001],
                      right=False, labels=["< 50 %", "50–80 %", "≥ 80 %"])
        by_overlap = found.groupby(bins, observed=False).mean()
        by_overlap.insert(0, "consultas", per_query.groupby(bins, observed=False).size())
        print("\nRecall@10 según el solape de lemas consulta-receta")
        print(by_overlap.round(3).to_string())
        by_overlap.round(3).to_csv(OUT / "by_overlap.csv", encoding="utf-8")

    print("\nConsultas que fallaban con TF-IDF y BM25 en el Hito 1 (posición; vacío = fuera del top-10)")
    print(per_query[per_query["qid"].isin(M1_FAILED)][["qid"] + [f"rank_{m}" for m in methods]]
          .to_string(index=False))
    failed_all = per_query[found.sum(axis=1) == 0]
    print(f"\nConsultas que fallan con TODOS los métodos: {len(failed_all)}")
    for row in failed_all.itertuples():
        print(f"  {row.qid} [{row.query_type}] {row.query}")

    # --- Conjuntos adicionales ---
    summary = {"n_chunks": len(chunks), "n_docs": n_docs, "methods": [LABELS[m] for m in methods],
               "peak_vram_gb": peak_vram, "main": main_table.round(4).to_dict(orient="index")}
    if "english" in sets:
        t = table("english")
        print(f"\n=== Consultas en inglés ({len(sets['english'])}) ===")
        print(t.round(3).to_string())
        t.round(3).to_csv(OUT / "english.csv", encoding="utf-8")
        summary["english"] = t.round(4).to_dict(orient="index")
    if "multi" in sets:
        t = table("multi", single=False)
        print(f"\n=== Consultas ambiguas con varias recetas relevantes ({len(sets['multi'])}) ===")
        print(t.round(3).to_string())
        t.round(3).to_csv(OUT / "multi.csv", encoding="utf-8")
        summary["multi"] = t.round(4).to_dict(orient="index")
    if top_scores is not None:
        ts = pd.DataFrame({"set": [n for n, _ in all_q], "qid": [q.get("qid") for _, q in all_q],
                           "top_rerank_score": top_scores})
        ts.to_csv(OUT / "top_scores.csv", index=False, encoding="utf-8")
        print("\nPuntuación del reranker del primer resultado (mediana por conjunto)")
        print(ts.groupby("set")["top_rerank_score"].describe()[["count", "min", "50%", "max"]].round(3))
    with open(OUT / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nResultados guardados en {OUT}")


if __name__ == "__main__":
    main()
