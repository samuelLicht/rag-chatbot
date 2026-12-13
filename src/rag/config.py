"""Configuración central del pipeline RAG.

Cada valor se puede sobrescribir con una variable de entorno del mismo nombre
(por ejemplo RAG_RERANK_MIN_SCORE=0.3) sin tocar el código.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env_str(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "si", "sí", "on"}


# ─── Rutas ────────────────────────────────────────────────────────────────────
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
EMBEDDINGS_PATH = PROJECT_ROOT / "data" / "processed" / "embeddings.npy"
INDEX_PATH = PROJECT_ROOT / "indexes" / "faiss.index"
INDEX_META_PATH = PROJECT_ROOT / "indexes" / "index_meta.json"

# ─── Modelos ──────────────────────────────────────────────────────────────────
# e5-small lee hasta 512 tokens (MiniLM solo 128) y es multilingüe.
EMBEDDING_MODEL = _env_str("RAG_EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
# Cross-encoder multilingüe: puntúa (pregunta, fragmento) y sirve como compuerta.
RERANKER_MODEL = _env_str("RAG_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
# Modelo NLI multilingüe para verificar que cada frase esté respaldada.
VERIFIER_MODEL = _env_str("RAG_VERIFIER_MODEL", "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7")
GENERATION_MODEL = _env_str("RAG_GENERATION_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")

# Copias del mismo modelo en formatos que el chatbot no usa (ONNX, OpenVINO,
# TensorFlow, Flax). No se descargan, y la caché local se valida sin ellas.
MODEL_IGNORE_PATTERNS = [
    "*.onnx", "onnx/*", "openvino/*", "*.h5", "tf_model*", "*.msgpack", "flax_model*",
    "rust_model.ot", "*.tflite", "coreml/*",
]

USE_RERANKER = _env_bool("RAG_USE_RERANKER", True)
USE_VERIFIER = _env_bool("RAG_USE_VERIFIER", True)

# ─── Recuperación ─────────────────────────────────────────────────────────────
# Candidatos que trae FAISS antes del reranking.
CANDIDATES_TOP_K = _env_int("RAG_CANDIDATES_TOP_K", 12)
# Fragmentos máximos que llegan al modelo.
CONTEXT_TOP_K = _env_int("RAG_CONTEXT_TOP_K", 4)
CONTEXT_MAX_CHARS = _env_int("RAG_CONTEXT_MAX_CHARS", 3500)

# Compuerta: si el mejor fragmento no llega a este puntaje, no se llama al LLM.
# Valores iniciales; ajústalos con `python scripts/evaluate.py --calibrate`.
RERANK_MIN_SCORE = _env_float("RAG_RERANK_MIN_SCORE", 0.20)
# Fragmentos adicionales se incluyen solo si superan este puntaje.
RERANK_KEEP_SCORE = _env_float("RAG_RERANK_KEEP_SCORE", 0.10)
# Compuerta alternativa cuando el reranker está desactivado (similitud coseno e5).
DENSE_MIN_SCORE = _env_float("RAG_DENSE_MIN_SCORE", 0.82)

# ─── Generación ───────────────────────────────────────────────────────────────
MAX_NEW_TOKENS = _env_int("RAG_MAX_NEW_TOKENS", 384)

# ─── Conversación ─────────────────────────────────────────────────────────────
# Intercambios anteriores (usuario + asistente) que ve el modelo.
HISTORY_TURNS = _env_int("RAG_HISTORY_TURNS", 3)
# Reescribir cada pregunta con historial como una pregunta independiente antes de buscar.
REWRITE_FOLLOWUPS = _env_bool("RAG_REWRITE_FOLLOWUPS", True)

# ─── Verificación ─────────────────────────────────────────────────────────────
# Probabilidad mínima de "entailment" para conservar una frase de la respuesta.
VERIFIER_MIN_ENTAILMENT = _env_float("RAG_VERIFIER_MIN_ENTAILMENT", 0.50)
