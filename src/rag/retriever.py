import json
from pathlib import Path

from rag.embeddings import create_embeddings, resolve_model_path
from rag.vector_store import search_index


def load_chunks(path: Path) -> list[dict]:
    """Load processed chunks from a JSONL file."""
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def retrieve_context(
    query: str,
    chunks: list[dict],
    index,
    embedding_model,
    top_k: int = 12,
    min_score: float = 0.0,
) -> list[dict]:
    """Retrieve candidate chunks for a user query with dense search."""
    # The same embedding model used at build time must encode the query.
    query_embedding = create_embeddings([query], embedding_model, show_progress_bar=False, kind="query")
    scores, indexes = search_index(index, query_embedding, min(top_k, len(chunks)))

    results = []
    for score, chunk_index in zip(scores, indexes):
        if chunk_index == -1 or float(score) < min_score:
            continue

        chunk = chunks[int(chunk_index)]
        results.append(
            {
                "score": float(score),
                "dense_score": float(score),
                "id": chunk["id"],
                "title": chunk.get("title", ""),
                "source": chunk["source"],
                "text": chunk["text"],
            }
        )

    return results


def load_reranker(model_name: str, local_files_only: bool = True):
    """Load a cross-encoder that scores (question, chunk) pairs."""
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as error:
        raise ImportError("Install sentence-transformers to use the reranker.") from error

    model_path = resolve_model_path(model_name, local_files_only)
    # Single-label cross-encoders return a sigmoid probability between 0 and 1.
    return CrossEncoder(model_path, max_length=512)


def rerank(query: str, results: list[dict], reranker) -> list[dict]:
    """Score every candidate against the question and sort by that score.

    The reranker reads question and chunk together, so its score is a much
    better signal of "this chunk answers the question" than cosine similarity.
    """
    if not results:
        return []

    pairs = [(query, result["text"]) for result in results]
    scores = reranker.predict(pairs, show_progress_bar=False)

    reranked = []
    for result, score in zip(results, scores):
        item = dict(result)
        item["rerank_score"] = _to_probability(float(score))
        item["score"] = item["rerank_score"]
        reranked.append(item)

    reranked.sort(key=lambda item: item["score"], reverse=True)
    return reranked


def select_context(results: list[dict], min_score: float, keep_score: float, top_k: int) -> list[dict]:
    """Apply the relevance gate.

    Returns an empty list when even the best chunk is below min_score: in that
    case the question is not covered by the knowledge base and the LLM must not
    be called. Otherwise keeps the best chunk plus any other chunk above keep_score.
    """
    if not results or results[0]["score"] < min_score:
        return []

    selected = [results[0]]
    for result in results[1:]:
        if len(selected) >= top_k:
            break
        if result["score"] >= keep_score:
            selected.append(result)
    return selected


def format_context(results: list[dict], max_chars: int = 3500) -> str:
    """Format retrieved chunks as numbered blocks for the generation prompt."""
    context_blocks = []
    used_chars = 0

    for number, result in enumerate(results, start=1):
        block = f"[{number}] {result['text'].strip()}"
        if context_blocks and used_chars + len(block) > max_chars:
            break
        context_blocks.append(block)
        used_chars += len(block)

    return "\n\n".join(context_blocks)


def _to_probability(score: float) -> float:
    """Some cross-encoders return raw logits; map them to 0..1."""
    if 0.0 <= score <= 1.0:
        return score
    import math

    return 1.0 / (1.0 + math.exp(-score))
