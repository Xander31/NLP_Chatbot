"""Cliente del LLM (servidor Ollama de la UC3M) con caché en disco.

Hito 2, Fase 0. Adapta la celda "Choosing the LLM backend" y la función
llm_chat() de RAG_and_DSPy_students.ipynb (S3) y el cliente de
Prompting_LLMs_students.ipynb (S1.1). Diapositiva de referencia:
20261203_Prompting_RAG.pdf, 15/38 ("Prompting with Ollama: the UC3M server").

  - Servidor: https://yiyuan.tsc.uc3m.es (Final_Project.pdf, S7).
  - La clave NUNCA está en el código: se lee de la variable de entorno
    UC3M_LLM_KEY (indicaciones del Hito 2; Prompting_RAG.pdf, 15/38).
  - Temperatura 0 (indicaciones del Hito 2; Prompting_RAG.pdf, 11/38).
  - Caché en disco: el servidor es compartido ("cache the answers, test on
    small samples", 15/38). Cada respuesta se guarda en
    results/generation/llm_cache.jsonl con el tiempo que tardó la llamada
    original, así que repetir una evaluación no vuelve a cargar el servidor y
    el tiempo de respuesta medido sigue siendo el real.

Backends (como en el notebook de clase):
  - "uc3m"  (por defecto): servidor de la UC3M, necesita UC3M_LLM_KEY.
  - "local": Ollama en este PC (respaldo si el servidor falla). Con 8 GB de
             VRAM, qwen3:8b en Q4_K_M ocupa ~5,2 GB: liberad antes la GPU de
             los modelos de embeddings y del reranker.
Se elige con la variable de entorno LLM_BACKEND (uc3m | local).

Uso rápido (desde la raíz del repo):
    python src/llm.py            # prueba de conexión con los dos modelos
"""
import hashlib
import json
import os
import re
import time
from pathlib import Path

import ollama

ROOT = Path(__file__).resolve().parents[1]
CACHE_PATH = ROOT / "results" / "generation" / "llm_cache.jsonl"

UC3M_URL = "https://yiyuan.tsc.uc3m.es"
LOCAL_URL = "http://localhost:11434"

# Modelos (Final_Project.pdf S7: llama3.1:8b, qwen3:8b, gemma3:4b)
GENERATOR_MODEL = "qwen3:8b"     # genera las respuestas del chatbot
JUDGE_MODEL = "llama3.1:8b"      # juez: modelo DISTINTO del generador (part2.pdf, 6/19: self-preference)

_client = None
_cache = None


def get_client():
    """Crea (una sola vez) el cliente de Ollama según LLM_BACKEND."""
    global _client
    if _client is None:
        backend = os.environ.get("LLM_BACKEND", "uc3m")
        if backend == "uc3m":
            key = os.environ.get("UC3M_LLM_KEY")
            if not key:
                raise RuntimeError(
                    "Falta la variable de entorno UC3M_LLM_KEY con la clave del servidor "
                    "(Final_Project.pdf, S7). No la escribáis en el código ni en el repo.")
            _client = ollama.Client(host=UC3M_URL, headers={"X-API-KEY": key})
        elif backend == "local":
            _client = ollama.Client(host=LOCAL_URL)
        else:
            raise ValueError(f"LLM_BACKEND desconocido: {backend!r} (uc3m | local)")
    return _client


def _strip_thinking(text):
    """Quita el bloque <think>...</think> de los modelos con razonamiento (qwen3),
    igual que _strip_thinking() del notebook de clase."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def _load_cache():
    global _cache
    if _cache is None:
        _cache = {}
        if CACHE_PATH.exists():
            with open(CACHE_PATH, encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    _cache[row["key"]] = row
    return _cache


def _cache_key(model, messages, temperature, max_tokens, format):
    raw = json.dumps([model, messages, temperature, max_tokens, format],
                     sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def llm_chat(messages, model=GENERATOR_MODEL, temperature=0.0, max_tokens=512,
             format=None, use_cache=True):
    """Envía una lista de mensajes {"role", "content"} y devuelve (texto, segundos).

    format: None, "json" o un esquema JSON (p. ej. MiModelo.model_json_schema())
            para restringir la salida (Prompting_RAG.pdf, 10/38: structured outputs).
    segundos: duración de la llamada original (también cuando sale de la caché).
    Solo se cachean las llamadas deterministas (temperatura 0), como en clase.
    """
    cache = _load_cache()
    key = _cache_key(model, messages, temperature, max_tokens, format)
    if use_cache and temperature == 0 and key in cache:
        return cache[key]["text"], cache[key]["seconds"]

    client = get_client()
    kwargs = dict(model=model, messages=messages, format=format,
                  options={"temperature": temperature, "num_predict": max_tokens,
                           "num_ctx": 8192})
    # qwen3 razona por defecto ("thinking mode", Prompting_RAG.pdf 8/38); lo
    # desactivamos para que no gaste tokens ni tiempo en el RAG. Si el servidor
    # no admite el parámetro, se repite sin él y se quita <think> a mano.
    if model.startswith("qwen3"):
        kwargs["think"] = False
    for attempt in range(3):   # el servidor es compartido: reintentar si falla puntualmente
        t0 = time.time()
        try:
            try:
                resp = client.chat(**kwargs)
            except (TypeError, ollama.ResponseError):
                if "think" not in kwargs:
                    raise
                kwargs.pop("think")
                t0 = time.time()
                resp = client.chat(**kwargs)
            break
        except Exception as e:                    # error de red o servidor saturado
            status = getattr(e, "status_code", None)
            if status in (401, 403):              # clave incorrecta: reintentar no sirve
                raise RuntimeError(
                    f"El servidor rechaza la clave (HTTP {status}). Revisad que UC3M_LLM_KEY "
                    "contiene exactamente la clave del enunciado (Final_Project.pdf, S7), "
                    "sin espacios ni caracteres de más.") from None
            if attempt == 2:
                raise
            wait = 10 * (attempt + 1)
            print(f"  [llm] {type(e).__name__}: {e} -> reintento en {wait} s")
            time.sleep(wait)
    seconds = time.time() - t0
    text = _strip_thinking(resp["message"]["content"])

    if temperature == 0:
        row = {"key": key, "model": model, "text": text, "seconds": round(seconds, 3)}
        cache[key] = row
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(CACHE_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return text, seconds


if __name__ == "__main__":
    for m in (GENERATOR_MODEL, JUDGE_MODEL):
        text, s = llm_chat([{"role": "user", "content": "Di hola en una frase corta."}],
                           model=m, use_cache=False)
        print(f"{m}: {text!r} ({s:.1f} s)")
