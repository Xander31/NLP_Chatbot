"""Evaluación de la generación: un conjunto de prueba y un número por requisito (Hito 2, Fases 5 y 6).

Noveno paso del pipeline. Sigue las indicaciones del Hito 2 ("Evaluación de la
generación"), Prompting_RAG_part2.pdf (5–8/19) y RAG_and_DSPy_students.ipynb S3.3–3.5.

Conjuntos de prueba:
  - main:       las 69 consultas de queries.jsonl (respuesta en la colección).
  - abstention: 20 preguntas sin respuesta en la colección (data/eval/abstention.jsonl):
                10 ajenas a la cocina y 10 de platos que no están en el corpus.
  - english:    15 consultas de queries.jsonl traducidas al inglés (data/eval/english.jsonl).

Métricas (Final_Project.pdf S4.1 y Tabla 3; part2.pdf 7/19):
  - Citas:       % de respuestas con cita; % cuyas citas están entre las recuperadas;
                 % que cita la receta de origen (automático).
  - Abstención:  % de abstenciones en las preguntas sin respuesta; % de falsas
                 abstenciones en las que sí la tienen (automático).
  - Idioma:      % de respuestas en el idioma de la pregunta (langdetect).
  - Fidelidad y relevancia: LLM como juez (llama3.1:8b, distinto del generador),
                 una llamada por criterio, salida JSON con el razonamiento ANTES del
                 veredicto (Prompting_RAG.pdf 9–10/38; part2.pdf 6/19), sobre 30
                 respuestas. Se valida con las etiquetas manuales del grupo
                 (results/generation/manual_labels.csv): acuerdo y kappa de Cohen.
  - Cobertura documental: % de consultas respondidas con información de la colección
                 (no se abstiene y cita al menos una receta recuperada).
  - Tiempo de respuesta: mediana y percentil 90, recuperación y generación por separado.

Análisis de errores (part2.pdf 8/19): cada consulta de "main" que no cita su
receta se clasifica como fallo de RECUPERACIÓN (la receta no estaba en el
contexto) o de GENERACIÓN (estaba, pero el LLM no la usó o se abstuvo).

Servidor compartido (indicaciones del Hito 2): probad antes con --limit 5 y no
lancéis la evaluación completa en las últimas horas antes de la entrega. Todas
las llamadas se guardan en caché (src/llm.py): repetir no vuelve a llamar.

Uso (desde la raíz del repo; necesita UC3M_LLM_KEY y los índices densos):
    python src/eval_generation.py --limit 5      # prueba con 5 preguntas por conjunto
    python src/eval_generation.py                # evaluación completa (≈ 104 + 60 llamadas)
    python src/eval_generation.py --skip-judge   # sin LLM como juez
"""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel

from llm import GENERATOR_MODEL, JUDGE_MODEL, llm_chat
from rag import RETRIEVAL_METHOD, rag_answer
from retrieval import K_CONTEXT, Retriever

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "data" / "eval"
OUT = ROOT / "results" / "generation"
MANUAL_PATH = OUT / "manual_labels.csv"
SEED = 42
JUDGE_N = 30          # respuestas que evalúa el juez y que el grupo etiqueta a mano (part2.pdf 6/19: 20–30)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# --- LLM como juez (notebook S3.5; Prompting_RAG.pdf 9–10/38; part2.pdf 6/19) ----
class FaithfulnessVerdict(BaseModel):
    reasoning: str                    # el razonamiento va ANTES del veredicto (9/38)
    faithful: bool
    unsupported_statements: list[str]


class RelevanceVerdict(BaseModel):
    reasoning: str
    relevant: bool


JUDGE_FAITH_SYSTEM = (
    "Evalúas las respuestas de un chatbot de recetas. Dadas las RECETAS (el contexto) y la "
    "RESPUESTA, decide si TODAS las afirmaciones de la RESPUESTA están respaldadas por las "
    "recetas. Una afirmación no respaldada es un dato, cantidad, tiempo o paso que aparece en "
    "la RESPUESTA pero no en ninguna receta. Lo que las recetas dicen y la respuesta omite NO "
    "cuenta: solo juzgas lo que la respuesta afirma. Las citas [doc_XXXXX] no son afirmaciones. "
    "En unsupported_statements copia literalmente las frases de la RESPUESTA no respaldadas; "
    "faithful es true si y solo si esa lista está vacía. Primero razona y después da el "
    'veredicto. Devuelve JSON: {"reasoning": ..., "faithful": true/false, '
    '"unsupported_statements": [...]}')

JUDGE_REL_SYSTEM = (
    "Evalúas las respuestas de un chatbot de recetas. Dada la PREGUNTA y la RESPUESTA, decide "
    "si la respuesta atiende a lo que se pregunta (aunque no sepas si es correcta). Primero "
    'razona y después da el veredicto. Devuelve JSON: {"reasoning": ..., "relevant": true/false}')


def judge(system, user, schema, model=JUDGE_MODEL):
    raw, _ = llm_chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                      model=model, format=schema.model_json_schema(), max_tokens=600)
    try:
        return schema.model_validate_json(raw)
    except Exception:
        return None                    # JSON no válido: se cuenta aparte


def _words(text):
    import re
    import unicodedata
    t = "".join(c for c in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(c) != "Mn")
    return [w for w in re.findall(r"\w+", t) if len(w) > 2]


def statement_in_answer(statement, answer, min_frac=0.7):
    """¿La frase que el juez marca como no respaldada está de verdad en la respuesta?
    Al menos el 70 % de sus palabras deben aparecer en ella. La evaluación completa
    mostró que llama3.1:8b lista a veces frases que la respuesta no contiene (q004)."""
    sw, aw = _words(statement), set(_words(answer))
    return bool(sw) and sum(w in aw for w in sw) / len(sw) >= min_frac


def context_text(chunk_ids, chunk_text):
    """Las mismas recetas (fragmentos) que vio el generador, con su [doc_id]."""
    return "\n\n".join(f"[{c.rsplit('_c', 1)[0]}]\n{chunk_text[c]}" for c in chunk_ids)


def cohen_kappa(a, b):
    """Kappa de Cohen para dos listas de etiquetas binarias (part2.pdf 6/19)."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    po = np.mean(a == b)
    pe = np.mean(a) * np.mean(b) + np.mean(~a) * np.mean(~b)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def pct(x):
    x = [v for v in x if v is not None]
    return round(100 * float(np.mean(x)), 1) if x else None


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=None,
                        help="solo las N primeras preguntas de cada conjunto (prueba)")
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--judge-models", nargs="+", default=[JUDGE_MODEL, "qwen3:8b"],
                        help="modelos juez a comparar con las etiquetas manuales. llama3.1:8b es "
                             "distinto del generador; qwen3:8b es el mismo modelo que genera "
                             "(riesgo de autopreferencia, part2.pdf 6/19), pero razona mejor")
    parser.add_argument("--min-score", type=float, default=None,
                        help="umbral del reranker para abstenerse sin llamar al LLM (opcional)")
    args = parser.parse_args()

    sets = {"main": read_jsonl(ROOT / "queries.jsonl"),
            "abstention": read_jsonl(EVAL_DIR / "abstention.jsonl"),
            "english": read_jsonl(EVAL_DIR / "english.jsonl")}
    if args.limit:
        sets = {k: v[:args.limit] for k, v in sets.items()}

    retriever = Retriever()            # bi-encoder + reranker en la GPU (≈ 2,2 GB fp16)
    chunk_text = {c["chunk_id"]: c["text"] for c in retriever.chunks}

    # --- 1. Generación ---
    answers = []
    for name, qs in sets.items():
        print(f"\n== {name}: {len(qs)} preguntas ==")
        for q in qs:
            out = rag_answer(retriever, q["query"], k=K_CONTEXT, method=RETRIEVAL_METHOD,
                             min_score=args.min_score,
                             expected_lang="en" if name == "english" else "es")
            rel = set(q.get("relevant_ids", []))
            out.update({"set": name, "qid": q["qid"], "query_type": q.get("query_type"),
                        "category": q.get("category"), "relevant_ids": sorted(rel),
                        "source_in_context": bool(rel & set(out["retrieved"])) if rel else None,
                        "cites_source": bool(rel & set(out["cited"])) if rel else None})
            answers.append(out)
            flag = "ABST" if out["abstains"] else f"cita {out['cited']}"
            print(f"  {q['qid']}: {flag} ({out['t_generation']:.1f} s)")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "answers.jsonl", "w", encoding="utf-8") as f:
        for a in answers:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    df = pd.DataFrame(answers)

    # --- 2. LLM como juez sobre una muestra de respuestas (no abstenciones) ---
    main_answered = df[(df["set"] == "main") & (~df["abstains"])]
    sample_idx = sorted(random.Random(SEED).sample(list(main_answered.index),
                                                   min(JUDGE_N, len(main_answered))))
    verdicts_by_model = {}
    if not args.skip_judge:
        for jm in args.judge_models:
            print(f"\n== Juez ({jm}) sobre {len(sample_idx)} respuestas ==")
            verdicts = []
            for i in sample_idx:
                a = df.loc[i]
                ctx = context_text(a["retrieved_chunks"], chunk_text)
                fv = judge(JUDGE_FAITH_SYSTEM, f"RECETAS:\n{ctx}\n\nRESPUESTA:\n{a['answer']}",
                           FaithfulnessVerdict, jm)
                rv = judge(JUDGE_REL_SYSTEM, f"PREGUNTA:\n{a['question']}\n\nRESPUESTA:\n{a['answer']}",
                           RelevanceVerdict, jm)
                checked = [st for st in fv.unsupported_statements
                           if statement_in_answer(st, a["answer"])] if fv else None
                verdicts.append({"qid": a["qid"], "judge": jm,
                                 "faithful": fv.faithful if fv else None,
                                 "unsupported": fv.unsupported_statements if fv else None,
                                 # veredicto verificado: solo cuentan las frases que están en la respuesta
                                 "faithful_verified": (len(checked) == 0) if fv else None,
                                 "unsupported_in_answer": checked,
                                 "faith_reasoning": fv.reasoning if fv else None,
                                 "relevant": rv.relevant if rv else None,
                                 "rel_reasoning": rv.reasoning if rv else None})
                print(f"  {a['qid']}: fiel={verdicts[-1]['faithful']} (verificado "
                      f"{verdicts[-1]['faithful_verified']}) relevante={verdicts[-1]['relevant']}")
            verdicts_by_model[jm] = verdicts
            with open(OUT / f"judge_{jm.replace(':', '-')}.jsonl", "w", encoding="utf-8") as f:
                for v in verdicts:
                    f.write(json.dumps(v, ensure_ascii=False) + "\n")

    # Muestra para la revisión manual: se escribe UNA vez y no se sobrescribe
    # (contiene las etiquetas del grupo). El grupo etiqueta SIN mirar al juez.
    sample_md = OUT / "manual_review_sample.md"
    with open(sample_md, "w", encoding="utf-8") as f:
        f.write("# Muestra para la revisión manual (fidelidad y relevancia)\n\n"
                "Etiquetad en manual_labels.csv (1 = sí, 0 = no) ANTES de mirar judge_*.jsonl.\n\n")
        for i in sample_idx:
            a = df.loc[i]
            f.write(f"## {a['qid']}\n\n**Pregunta:** {a['question']}\n\n**Respuesta:** {a['answer']}\n\n"
                    f"**Recetas recuperadas:**\n\n```\n{context_text(a['retrieved_chunks'], chunk_text)}\n```\n\n")
    if not MANUAL_PATH.exists() and not args.limit:
        with open(MANUAL_PATH, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["qid", "human_faithful", "human_relevant", "notes"])
            for i in sample_idx:
                w.writerow([df.loc[i, "qid"], "", "", ""])
        print(f"\nPlantilla para etiquetar a mano: {MANUAL_PATH.relative_to(ROOT)} "
              f"(leed {sample_md.relative_to(ROOT)})")

    # --- 3. Métricas por requisito ---
    main = df[df["set"] == "main"]
    abst = df[df["set"] == "abstention"]
    eng = df[df["set"] == "english"]
    answered = main[~main["abstains"]]
    called = df[df["llm_called"]]
    m = {
        "generator": GENERATOR_MODEL, "judges": list(verdicts_by_model), "retrieval": RETRIEVAL_METHOD,
        "k_context": K_CONTEXT, "temperature": 0, "n": {k: int((df["set"] == k).sum()) for k in sets},
        "citas_con_cita_pct": pct((answered["cited"].str.len() > 0).tolist()),
        "citas_subconjunto_recuperadas_pct": pct(answered["cited_subset_retrieved"].tolist()),
        "citas_receta_origen_pct": pct(main["cites_source"].tolist()),
        "citas_receta_origen_si_en_contexto_pct": pct(main[main["source_in_context"] == True]["cites_source"].tolist()),  # noqa: E712
        "receta_origen_en_contexto_pct": pct(main["source_in_context"].tolist()),
        "abstencion_correcta_pct": pct(abst["abstains"].tolist()),
        "abstencion_correcta_fuera_dominio_pct": pct(abst[abst["category"] == "fuera_de_dominio"]["abstains"].tolist()),
        "abstencion_correcta_plato_ausente_pct": pct(abst[abst["category"] == "plato_ausente"]["abstains"].tolist()),
        "falsas_abstenciones_pct": pct((main["abstention_kind"] == "total").tolist()),
        "abstenciones_parciales_pct": pct((main["abstention_kind"] == "parcial").tolist()),
        "ingles_cita_receta_origen_pct": pct(eng["cites_source"].tolist()),
        "ingles_receta_origen_en_contexto_pct": pct(eng["source_in_context"].tolist()),
        "ingles_abstenciones_pct": pct(eng["abstains"].tolist()),
        "idioma_correcto_pct": pct(df["same_language"].tolist()),
        "idioma_correcto_ingles_pct": pct(eng["same_language"].tolist()),
        "idioma_correcto_espanol_pct": pct(df[df["set"] != "english"]["same_language"].tolist()),
        "cobertura_documental_pct": pct(((main["abstention_kind"] != "total") & main["cited"].str.len().gt(0)
                                         & main["cited_subset_retrieved"]).tolist()),
        "tiempo_recuperacion_s": {"mediana": round(float(df["t_retrieval"].median()), 2),
                                  "p90": round(float(df["t_retrieval"].quantile(0.9)), 2)},
        "tiempo_generacion_s": {"mediana": round(float(called["t_generation"].median()), 2),
                                "p90": round(float(called["t_generation"].quantile(0.9)), 2)},
        "tiempo_total_s": {"mediana": round(float(called["t_total"].median()), 2),
                           "p90": round(float(called["t_total"].quantile(0.9)), 2)},
    }
    # Etiquetas manuales del grupo (la referencia, part2.pdf 6/19)
    labels = pd.read_csv(MANUAL_PATH, dtype=str).fillna("") if MANUAL_PATH.exists() else None
    if labels is not None:
        hf = labels[labels["human_faithful"].isin(["0", "1"])]
        hr = labels[labels["human_relevant"].isin(["0", "1"])]
        if len(hf):
            m["humano"] = {"n": int(len(hf)), "fidelidad_pct": pct((hf["human_faithful"] == "1").tolist()),
                           "relevancia_pct": pct((hr["human_relevant"] == "1").tolist())}
    # Cada juez: sus porcentajes y su acuerdo con el grupo (acuerdo y kappa de Cohen)
    m["jueces"] = {}
    for jm, verdicts in verdicts_by_model.items():
        js = {"n": len(verdicts),
              "json_valido_pct": pct([v["faithful"] is not None for v in verdicts]),
              "fidelidad_pct": pct([v["faithful"] for v in verdicts]),
              "fidelidad_verificada_pct": pct([v["faithful_verified"] for v in verdicts]),
              "relevancia_pct": pct([v["relevant"] for v in verdicts])}
        if labels is not None:
            jv = {v["qid"]: v for v in verdicts}
            for crit, hcol in [("faithful", "human_faithful"), ("faithful_verified", "human_faithful"),
                               ("relevant", "human_relevant")]:
                pairs = [(r[hcol] == "1", bool(jv[r["qid"]][crit])) for _, r in labels.iterrows()
                         if r[hcol] in ("0", "1") and r["qid"] in jv and jv[r["qid"]][crit] is not None]
                if pairs:
                    h, j = zip(*pairs)
                    js[f"acuerdo_{crit}"] = {"n": len(pairs), "coinciden": int(sum(x == y for x, y in pairs)),
                                             "acuerdo_pct": pct([x == y for x, y in pairs]),
                                             "kappa": round(cohen_kappa(h, j), 3)}
        m["jueces"][jm] = js
    with open(OUT / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2, ensure_ascii=False)
    print("\n== Métricas ==")
    print(json.dumps(m, indent=2, ensure_ascii=False))

    # --- 4. Análisis de errores (part2.pdf 8/19) ---
    def diagnose(a):
        if a["cites_source"] and a["abstention_kind"] == "parcial":
            return "generación: cita la receta pero añade que no tiene información"
        if a["cites_source"]:
            return "acierto"
        if not a["source_in_context"]:
            return "recuperación: la receta no estaba en el contexto"
        if a["abstains"]:
            return "generación: falsa abstención"
        if not a["cited"]:
            return "generación: no cita ninguna receta"
        if not a["cited_subset_retrieved"]:
            return "generación: cita ids no recuperados"
        return "generación: cita otra receta"
    errors = main.assign(diagnosis=main.apply(diagnose, axis=1))
    errors[["qid", "query_type", "diagnosis", "relevant_ids", "retrieved", "cited", "question",
            "answer"]].to_csv(OUT / "errors.csv", index=False, encoding="utf-8")
    print("\n== Diagnóstico de las respuestas de 'main' ==")
    print(errors["diagnosis"].value_counts().to_string())
    wrong_abst = abst[~abst["abstains"]]
    if len(wrong_abst):
        print("\nPreguntas sin respuesta en las que NO se abstuvo (generación: no aplica la regla 3):")
        for _, a in wrong_abst.iterrows():
            print(f"  {a['qid']} [{a['category']}] {a['question']}\n     -> {a['answer'][:200]}")

    # --- 5. ¿Serviría un umbral del reranker para abstenerse antes de generar? (32/38) ---
    if df["top_score"].notna().any():
        s_in = main["top_score"].dropna().values
        s_out = abst["top_score"].dropna().values
        print(f"\nPuntuación del reranker de la mejor receta: con respuesta mediana {np.median(s_in):.3f} "
              f"(mín {s_in.min():.3f}); sin respuesta mediana {np.median(s_out):.3f} (máx {s_out.max():.3f})")
    print(f"\nResultados en {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
