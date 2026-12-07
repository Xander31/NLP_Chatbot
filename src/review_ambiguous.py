"""Revisión manual de las consultas ambiguas con varias recetas relevantes (Hito 2).

Completa src/ambiguous_queries.py (sugerencia 1 de la corrección del Hito 1).
El borrador data/eval/queries_multi_draft.jsonl solo tiene las recetas
competidoras que la revisión del Hito 1 citaba por su título; cuando decía
"etc." o "unas 40 recetas", faltan. Para encontrarlas sin leer 19.410 recetas se
usa *pooling*, como en las evaluaciones TREC: para cada consulta se juntan los
10 primeros documentos de BM25, de la densa (bge-m3) y de la híbrida con
re-ranking, más las recetas del borrador, y una persona decide cuáles son
correctas.

Sesgo conocido (se declara en el informe): una receta correcta que ningún
método recupere entre los 10 primeros no entra en la lista.

Pasos:
  1. python src/review_ambiguous.py --make
     -> results/query_review/ambiguas_revision.csv (una fila por consulta y receta candidata)
  2. El grupo rellena la columna "relevante" (en Excel guardad como "CSV UTF-8"):
       1 = la receta cumple TODO lo que pide la consulta (mismo criterio que en el Hito 1)
       0 = no lo cumple
       D = en cualquier fila de una consulta: descartar la consulta entera
           (p. ej. demasiadas recetas válidas, como q089 "gelatina y agua")
     Las recetas del borrador vienen con 1 ya puesto: comprobadlas igualmente.
  3. python src/review_ambiguous.py --finalize
     -> data/eval/queries_multi.jsonl, que evaluate.py mide con Hit@K y MRR.

Uso (desde la raíz del repo; --make necesita los índices densos y la GPU):
    python src/review_ambiguous.py --make
    python src/review_ambiguous.py --finalize
"""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / "data" / "eval" / "queries_multi_draft.jsonl"
REVIEW_CSV = ROOT / "results" / "query_review" / "ambiguas_revision.csv"
OUTPUT = ROOT / "data" / "eval" / "queries_multi.jsonl"
POOL_DEPTH = 10      # documentos de cada método que entran en la lista
FIELDS = ["qid", "query", "doc_id", "title", "origen", "relevante", "ingredientes (inicio)"]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def make():
    if REVIEW_CSV.exists():
        raise SystemExit(f"{REVIEW_CSV} ya existe: no se sobrescribe (puede tener vuestras marcas).")
    from retrieval import Retriever, to_documents
    draft = read_jsonl(DRAFT)
    retriever = Retriever()
    first_chunk = {}
    for c in retriever.chunks:
        first_chunk.setdefault(c["doc_id"], c)
    rows = []
    for q in draft:
        origin = {d: ["borrador"] for d in q["relevant_ids"]}
        for method in ("bm25", "dense", "hybrid_rerank"):
            r, _ = retriever.search(q["query"], method)
            for d in to_documents(r, retriever.chunks, k=POOL_DEPTH):
                origin.setdefault(d, []).append(method)
        for d, src in origin.items():
            c = first_chunk[d]
            ingr = c["text"].split("Ingredientes:", 1)[-1].split("\n")[0].strip()[:220]
            rows.append({"qid": q["qid"], "query": q["query"], "doc_id": d, "title": c["title"],
                         "origen": "+".join(src),
                         "relevante": "1" if "borrador" in src else "",
                         "ingredientes (inicio)": ingr})
    REVIEW_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(REVIEW_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} filas ({len(draft)} consultas, {len(rows) / len(draft):.1f} candidatas por consulta) "
          f"-> {REVIEW_CSV.relative_to(ROOT)}")


def finalize():
    draft = {q["qid"]: q for q in read_jsonl(DRAFT)}
    with open(REVIEW_CSV, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    by_q = {}
    for r in rows:
        by_q.setdefault(r["qid"], []).append(r)
    out, discarded, pending = [], [], []
    for qid, rs in by_q.items():
        marks = [r["relevante"].strip().upper() for r in rs]
        if "D" in marks:
            discarded.append(qid)
            continue
        if any(m not in ("0", "1") for m in marks):
            pending.append(qid)
            continue
        rel = [r["doc_id"] for r in rs if r["relevante"].strip() == "1"]
        if not rel:
            discarded.append(qid)
            continue
        q = draft[qid]
        out.append({"qid": qid, "query_type": q["query_type"], "query": q["query"],
                    "relevant_ids": rel, "source_doc": q["source_doc"], "n_relevant": len(rel)})
    if pending:
        raise SystemExit(f"Faltan marcas (0/1/D) en: {', '.join(pending)}")
    with open(OUTPUT, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_rel = [r["n_relevant"] for r in out]
    print(f"{len(out)} consultas validadas -> {OUTPUT.relative_to(ROOT)} "
          f"(recetas correctas por consulta: media {sum(n_rel) / max(len(n_rel), 1):.1f}, máx {max(n_rel, default=0)})")
    print(f"Descartadas: {len(discarded)} {discarded}")
    print("Ahora: python src/evaluate.py  (tabla en results/retrieval/multi.csv)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--make", action="store_true")
    g.add_argument("--finalize", action="store_true")
    a = p.parse_args()
    make() if a.make else finalize()
