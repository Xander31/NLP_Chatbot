"""Embeddings de las recetas e índice en Chroma (Hito 2, Fase 2).

Séptimo paso del pipeline. Sigue RAG_and_DSPy_students.ipynb (S1.1, S2.3, S2.4)
y 20261203_Prompting_RAG.pdf (diapositivas 20–27/38):

  1. Longitud: cuenta los tokens de cada fragmento con el tokenizador del modelo
     y los compara con model.max_seq_length. El modelo trunca SIN AVISAR (S1.1),
     así que se informa del porcentaje de fragmentos truncados (indicaciones del
     Hito 2: "Indicad … qué porcentaje de fragmentos se trunca").
  2. Embeddings: se codifican todos los fragmentos UNA vez, normalizados
     (bi-encoder, 21/38). e5 necesita el prefijo "passage: " (22/38).
  3. Chroma: colección persistente con distancia coseno, ids = chunk_id y
     metadatos doc_id y title para citar y evaluar por documento (27/38).
  4. Comprobación: solapamiento del top-10 de Chroma (HNSW, aproximado) con la
     búsqueda exacta (producto matricial), como en el notebook S2.4.

Salidas (en data/processed/, no versionadas):
  - emb_<modelo>.npy             embeddings (float16) en el orden de chunks.jsonl
  - chroma_db/                   base de datos vectorial persistente
  - results/retrieval/index_<modelo>.json   estadísticas para el informe (sí se versiona)

RTX 5060 (8 GB): modelo en fp16 y batch_size de retrieval.EMB_MODELS (16 para
bge-m3 con hasta 1024 tokens, 64 para e5-base). Si aparece "CUDA out of memory",
bajad --batch-size (no max_seq_length, para no truncar). Uso típico de VRAM:
3–5 GB con bge-m3. Se imprime el pico medido.

Uso (desde la raíz del repo):
    python src/index_dense.py                    # bge-m3 (modelo principal)
    python src/index_dense.py --model e5-base    # modelo de comparación
    python src/index_dense.py --batch-size 8     # si falta memoria en la GPU
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from retrieval import (CHROMA_PATH, EMB_MODELS, PROCESSED, collection_name, encode_queries,
                       free_gpu, get_device, gpu_memory, load_chunks, load_encoder)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "retrieval"
SEED = 42
CHROMA_BATCH = 5000          # Chroma limita el tamaño de cada add() (máx. ~5.461)


def emb_path(emb_key):
    return PROCESSED / f"emb_{emb_key}.npy"


def token_stats(model, texts):
    """Número de tokens de cada texto con el tokenizador del propio modelo (S1.1)."""
    n_tokens = np.array([len(ids) for ids in model.tokenizer(texts, add_special_tokens=True)["input_ids"]])
    n_words = np.array([len(t.split()) for t in texts])
    limit = model.max_seq_length
    return {
        "max_seq_length": int(limit),
        "words_median": float(np.median(n_words)), "words_p90": float(np.percentile(n_words, 90)),
        "tokens_median": float(np.median(n_tokens)), "tokens_p90": float(np.percentile(n_tokens, 90)),
        "tokens_max": int(n_tokens.max()),
        "tokens_per_word": float(n_tokens.sum() / n_words.sum()),
        "truncated_pct": float(np.mean(n_tokens > limit) * 100),
        # porcentaje que truncaría la longitud nativa del modelo, a efectos de comparación
        "truncated_pct_at_512": float(np.mean(n_tokens > 512) * 100),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=sorted(EMB_MODELS), default="bge-m3")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="tamaño de lote (por defecto el de EMB_MODELS)")
    args = parser.parse_args()
    cfg = EMB_MODELS[args.model]
    batch_size = args.batch_size or cfg["batch_size"]

    import torch
    torch.manual_seed(SEED)
    device = get_device()
    chunks = load_chunks()
    texts = [cfg["passage_prefix"] + c["text"] for c in chunks]
    print(f"{len(chunks):,} fragmentos | modelo {cfg['name']} | batch_size {batch_size}")

    # 1. Longitud en tokens frente a max_seq_length
    model = load_encoder(args.model, device)
    stats = token_stats(model, texts)
    print(f"max_seq_length = {stats['max_seq_length']} | tokens: mediana {stats['tokens_median']:.0f}, "
          f"p90 {stats['tokens_p90']:.0f}, máx {stats['tokens_max']} | "
          f"{stats['tokens_per_word']:.2f} tokens/palabra | "
          f"truncados: {stats['truncated_pct']:.1f} % (con 512: {stats['truncated_pct_at_512']:.1f} %)")

    # 2. Embeddings normalizados (una sola vez). encode() ordena por longitud
    # internamente, así que el relleno (padding) es mínimo.
    t0 = time.time()
    emb = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=True).astype(np.float32)
    seconds = time.time() - t0
    print(f"Embeddings {emb.shape} en {seconds:.0f} s | pico de VRAM: {gpu_memory()} GB")
    np.save(emb_path(args.model), emb.astype(np.float16))

    # 3. Chroma persistente con distancia coseno (Prompting_RAG.pdf 27/38)
    import chromadb
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    name = collection_name(args.model)
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)
    col = client.get_or_create_collection(name, configuration={"hnsw": {"space": "cosine"}})
    for start in range(0, len(chunks), CHROMA_BATCH):
        part = chunks[start:start + CHROMA_BATCH]
        col.add(ids=[c["chunk_id"] for c in part],
                documents=[c["text"] for c in part],
                embeddings=emb[start:start + CHROMA_BATCH].tolist(),
                metadatas=[{"doc_id": c["doc_id"], "title": c["title"]} for c in part])
    print(f"Chroma: {col.count():,} vectores en la colección {name!r} ({CHROMA_PATH})")

    # 4. ¿Coincide el índice aproximado (HNSW) con la búsqueda exacta? (S2.4)
    queries = [json.loads(line)["query"] for line in open(ROOT / "queries.jsonl", encoding="utf-8")]
    q_emb = encode_queries(model, queries, args.model)
    row_of = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    overlaps = []
    for q in q_emb:
        exact = set(np.argsort(-(emb @ q))[:10].tolist())          # búsqueda exacta (ENN)
        res = col.query(query_embeddings=[q.tolist()], n_results=10, include=[])
        approx = {row_of[cid] for cid in res["ids"][0]}              # HNSW de Chroma (ANN)
        overlaps.append(len(exact & approx) / 10)
    overlap = float(np.mean(overlaps))
    print(f"Solapamiento del top-10 de Chroma con la búsqueda exacta: {overlap:.3f}")

    stats.update({"model": cfg["name"], "n_chunks": len(chunks), "dim": int(emb.shape[1]),
                  "batch_size": batch_size, "dtype": "float16" if device.type == "cuda" else "float32",
                  "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                  "encode_seconds": round(seconds, 1), "peak_vram_gb": gpu_memory(),
                  "hnsw_overlap_top10": round(overlap, 3)})
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / f"index_{args.model}.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"Estadísticas guardadas en results/retrieval/index_{args.model}.json")

    del model
    free_gpu()


if __name__ == "__main__":
    main()
