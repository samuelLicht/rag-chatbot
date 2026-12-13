"""Descarga a la caché local de Hugging Face todos los modelos que usa el chatbot.

El servidor carga los modelos con local_files_only=True, así que deben estar
descargados antes de iniciar Flask. Se ejecuta una sola vez (o al cambiar de modelo).
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag import config  # noqa: E402


def main() -> None:
    from huggingface_hub import snapshot_download

    models = [config.EMBEDDING_MODEL, config.GENERATION_MODEL]
    if config.USE_RERANKER:
        models.append(config.RERANKER_MODEL)
    if config.USE_VERIFIER:
        models.append(config.VERIFIER_MODEL)

    for model_name in models:
        print(f"⬇️  Descargando {model_name}...")
        path = snapshot_download(repo_id=model_name, ignore_patterns=config.MODEL_IGNORE_PATTERNS)
        print(f"   ✅ {path}")

    print("Modelos listos.")


if __name__ == "__main__":
    main()
