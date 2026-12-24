import json
from pathlib import Path

import faiss
import numpy as np
from google import genai
from google.genai.types import EmbedContentResponse

from rag_app.config import (
    CHUNKS_FILENAME,
    EMBED_MODEL,
    GEMINI_API_KEY,
    INDEX_FILENAME,
    VECTOR_DIR,
)


def _query_embedding(response: EmbedContentResponse) -> list[float]:
    if response.embeddings is None:
        raise RuntimeError("Gemini returned no embeddings")
    if len(response.embeddings) != 1:
        raise RuntimeError("Gemini returned an unexpected embedding count")

    values = response.embeddings[0].values
    if values is None:
        raise RuntimeError("Gemini returned an embedding without values")
    return values


def retrieve(
    question: str,
    vector_dir: str = VECTOR_DIR,
    k: int = 4,
) -> list[dict[str, object]]:
    """Embed a question and retrieve its closest FAISS document chunks."""
    if k <= 0:
        raise ValueError("k must be positive")

    gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    response = gemini_client.models.embed_content(
        model=EMBED_MODEL,
        contents=question,
    )
    embedding = _query_embedding(response)

    index_path = Path(vector_dir) / INDEX_FILENAME
    chunks_path = Path(vector_dir) / CHUNKS_FILENAME
    index = faiss.read_index(str(index_path))
    with chunks_path.open("r", encoding="utf-8") as chunks_file:
        records = json.load(chunks_file)

    query_vector = np.asarray([embedding], dtype=np.float32)
    faiss.normalize_L2(query_vector)
    scores, indices = index.search(query_vector, k)

    chunks: list[dict[str, object]] = []
    for index_number, score in zip(indices[0], scores[0], strict=True):
        if index_number < 0:
            continue
        record = records[index_number]
        chunks.append(
            {
                "text": record["text"],
                "source": record["source"],
                "page": record["page"],
                "score": float(score),
            }
        )
    return chunks
