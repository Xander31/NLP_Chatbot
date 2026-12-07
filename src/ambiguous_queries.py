"""Borrador de las consultas ambiguas con varias recetas relevantes (Hito 2).

Sugerencia 1 de la corrección del Hito 1: "Recuperar las consultas ambiguas con
varios relevant_ids, como planeáis, hará la evaluación más realista". También
lo pide Prompting_RAG_part2.pdf, 17/19 (lección 5: mirar las consultas difíciles).

queries.jsonl NO se toca (part2.pdf 17/19, lección 1: "Freeze your queries"):
estas consultas forman un conjunto ADICIONAL, que evaluate.py mide con Hit@K
(¿hay al menos una receta correcta en el top-K?) y MRR.

Qué hace: para cada consulta descartada por ambigua (criterio A en
results/query_review/revision_consultas.md), toma las recetas competidoras que
cita la revisión entre «comillas» y busca su doc_id en chunks.jsonl por título.
Las consultas descartadas solo por el criterio B (la receta no contiene la
respuesta) no se recuperan.

El resultado es un BORRADOR (data/eval/queries_multi_draft.jsonl): la revisión
dice a veces "etc." o "unas 40 recetas", así que la lista puede estar
incompleta. El grupo debe revisarlo a mano (completar o quitar relevant_ids,
o descartar consultas con demasiadas respuestas válidas) y guardarlo como
data/eval/queries_multi.jsonl. Solo entonces lo usa evaluate.py.

Uso (desde la raíz del repo):
    python src/ambiguous_queries.py
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "results" / "query_review" / "revision_consultas.md"
CANDIDATES = ROOT / "data" / "queries_candidates.jsonl"
CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
OUTPUT = ROOT / "data" / "eval" / "queries_multi_draft.jsonl"


def norm(title):
    return " ".join(title.lower().split())


def main():
    with open(CANDIDATES, encoding="utf-8") as f:
        cand = {r["qid"]: r for r in map(json.loads, f)}
    title_to_docs = {}
    with open(CHUNKS, encoding="utf-8") as f:
        for c in map(json.loads, f):
            for t in {c["title"], c["original_title"]}:
                title_to_docs.setdefault(norm(t), set()).add(c["doc_id"])

    # Filas de la tabla "Consultas descartadas": | qid | Tipo | Consulta | Criterio | Motivo |
    text = REVIEW.read_text(encoding="utf-8")
    section = text.split("## Consultas descartadas", 1)[1].split("\n## ", 1)[0]
    rows = []
    for line in section.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 5 and re.fullmatch(r"q\d{3}", cells[0]):
            rows.append(cells)

    out, n_complete = [], 0
    for qid, qtype, query, criterion, reason in rows:
        if "A" not in criterion:
            continue                      # criterio B: la receta no tiene la respuesta
        q = cand[qid]
        titles = re.findall(r"«([^»]+)»", reason)
        matched, unmatched = set(), []
        for t in titles:
            docs = title_to_docs.get(norm(t))
            if docs:
                matched |= docs
            else:
                unmatched.append(t)
        # Incompleta si la revisión dice "etc." o da un número de recetas mayor que las encontradas
        counts = [int(n) for n in re.findall(r"(\d+) (?:recetas|flanes|pasteles|milanesas)", reason)]
        incomplete = "etc" in reason or any(n > len(matched) + 1 for n in counts) or bool(unmatched)
        n_complete += not incomplete
        relevant = [q["doc_id"]] + sorted(matched - {q["doc_id"]})
        out.append({"qid": qid, "query_type": qtype, "query": q["query"],
                    "relevant_ids": relevant, "source_doc": q["doc_id"],
                    "competitors_cited": titles, "titles_not_found": unmatched,
                    "needs_review": incomplete, "review_note": reason})

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(out)} consultas ambiguas -> {OUTPUT.relative_to(ROOT)}")
    print(f"  completas según la revisión: {n_complete}; a revisar a mano: {len(out) - n_complete}")
    print("Revisadlas y guardad la versión validada como data/eval/queries_multi.jsonl")


if __name__ == "__main__":
    main()
