import numpy as np

from rag.config import EMBEDDING_MODEL, MODEL_IGNORE_PATTERNS

DEFAULT_EMBEDDING_MODEL = EMBEDDING_MODEL


def load_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL, local_files_only: bool = True):
    """Load a multilingual Hugging Face embedding model."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise ImportError("Install sentence-transformers to create embeddings.") from error

    # snapshot_download returns the cached folder when local_files_only=True.
    model_path = resolve_model_path(model_name, local_files_only)
    model = SentenceTransformer(model_path, local_files_only=local_files_only)
    # Keep the original name: e5 models need "query:" / "passage:" prefixes.
    model.rag_model_name = model_name
    return model


def create_embeddings(
    texts: list[str],
    model,
    show_progress_bar: bool = True,
    kind: str = "passage",
) -> np.ndarray:
    """Create normalized embeddings for cosine similarity.

    kind is "query" for user questions and "passage" for knowledge chunks.
    """
    prefix = embedding_prefix(getattr(model, "rag_model_name", ""), kind)
    embeddings = model.encode(
        [f"{prefix}{text}" for text in texts],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=show_progress_bar,
    )
    return embeddings.astype("float32")


def embedding_prefix(model_name: str, kind: str) -> str:
    """e5 models were trained with explicit prefixes; other models use none."""
    if "e5" in (model_name or "").lower():
        return "query: " if kind == "query" else "passage: "
    return ""


def resolve_model_path(model_name: str, local_files_only: bool) -> str:
    if "/" not in model_name:
        return model_name

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        return model_name

    # Same patterns as the download, so a cache without the skipped formats counts as complete.
    return snapshot_download(
        repo_id=model_name, local_files_only=local_files_only, ignore_patterns=MODEL_IGNORE_PATTERNS,
    )
