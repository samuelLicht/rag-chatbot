"""Construye chunks, embeddings e índice FAISS desde los documentos en data/raw."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag.chunker import ChunkingConfig, build_chunks, chunk_to_record
from rag.document_loader import load_documents
from rag import config
from rag.embeddings import DEFAULT_EMBEDDING_MODEL, create_embeddings, load_embedding_model
from rag.vector_store import save_faiss_index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Construye la base de conocimiento RAG.")
    # Rutas absolutas desde la raíz del proyecto: el script funciona igual si se
    # ejecuta desde la raíz o desde scripts/ (como hacen ejecutar_*.sh/.bat).
    parser.add_argument("--input-dir", type=Path, default=config.RAW_DIR)
    parser.add_argument("--chunks-path", type=Path, default=config.CHUNKS_PATH)
    parser.add_argument("--embeddings-path", type=Path, default=config.EMBEDDINGS_PATH)
    parser.add_argument("--index-path", type=Path, default=config.INDEX_PATH)
    parser.add_argument("--model-name", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--min-words", type=int, default=35)
    parser.add_argument("--target-words", type=int, default=140)
    parser.add_argument("--max-words", type=int, default=240)
    parser.add_argument("--skip-embeddings", action="store_true")
    parser.add_argument("--download-model", action="store_true",
                        help="Permite descargar el modelo de embeddings si no está en caché.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    documents = load_documents(args.input_dir)

    if not documents:
        raise SystemExit(f"No se encontraron documentos en {args.input_dir}.")

    chunk_config = ChunkingConfig(
        min_words=args.min_words,
        target_words=args.target_words,
        max_words=args.max_words,
    )

    records = []
    for document in documents:
        source = _relative_source(document["source"])
        chunks = build_chunks(document["text"], source, chunk_config)
        for chunk in chunks:
            record = chunk_to_record(chunk)
            record["id"] = f"chunk-{len(records) + 1:04d}"
            records.append(record)

    args.chunks_path.parent.mkdir(parents=True, exist_ok=True)
    with args.chunks_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    reviewed = sum(r["validation_status"] == "review" for r in records)
    print(f"✅ Documentos procesados: {len(documents)}")
    print(f"📦 Chunks creados: {len(records)}")
    print(f"⚠️  Chunks para revisar: {reviewed}")
    print(f"💾 Chunks guardados en: {args.chunks_path}")

    if args.skip_embeddings:
        print("Embeddings omitidos.")
        return

    model = load_embedding_model(args.model_name, local_files_only=not args.download_model)
    embeddings = create_embeddings([r["text"] for r in records], model, kind="passage")
    args.embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.embeddings_path, embeddings)
    save_faiss_index(embeddings, args.index_path)
    meta_path = args.index_path.parent / config.INDEX_META_PATH.name
    meta_path.write_text(
        json.dumps({"embedding_model": args.model_name, "chunks": len(records)}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"🔍 Índice FAISS guardado en: {args.index_path}")
    print(f"🧾 Modelo de embeddings registrado en: {meta_path}")


def _relative_source(source: str) -> str:
    """Store sources relative to the project so chunks.jsonl has no machine paths."""
    try:
        return Path(source).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return Path(source).as_posix()


if __name__ == "__main__":
    main()
