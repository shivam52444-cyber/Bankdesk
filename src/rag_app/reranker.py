from functools import lru_cache
from typing import Any

from rag_app.config import RERANKER_MODEL


@lru_cache(maxsize=1)
def _load_model() -> Any:
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANKER_MODEL)


def rerank(
    query: str,
    chunks: list[dict[str, object]],
    top_k: int = 4,
) -> list[dict[str, object]]:
    """Rerank chunks with a Cross-Encoder without mutating the input."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if not isinstance(chunks, list):
        raise TypeError("chunks must be a list")

    pairs: list[list[str]] = []
    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise TypeError("each chunk must be a dictionary")
        text = chunk.get("text")
        if not isinstance(text, str) or not text:
            raise TypeError("each chunk must contain non-empty text")
        pairs.append([query, text])

    if not pairs:
        return []

    raw_scores = _load_model().predict(pairs)
    scores = [float(score) for score in raw_scores]
    if len(scores) != len(chunks):
        raise RuntimeError("Cross-Encoder returned an unexpected score count")

    ranked = [
        {**chunk, "rerank_score": score}
        for chunk, score in zip(chunks, scores, strict=True)
    ]
    ranked.sort(key=lambda chunk: float(chunk["rerank_score"]), reverse=True)
    return ranked[:top_k]
