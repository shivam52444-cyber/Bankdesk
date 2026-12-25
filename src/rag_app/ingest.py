import json
import time
from pathlib import Path
from typing import TypedDict, cast

import faiss
import numpy as np
from google import genai
from google.genai.errors import ClientError
from google.genai.types import ContentListUnion, EmbedContentResponse
from pypdf import PdfReader

from rag_app.config import (
    CHUNKS_FILENAME,
    EMBED_MODEL,
    GEMINI_API_KEY,
    INDEX_FILENAME,
    PDF_DIR,
    VECTOR_DIR,
)

CHUNK_SIZE: int = 800
CHUNK_OVERLAP: int = 150
EMBED_BATCH_SIZE: int = 50


class ChunkRecord(TypedDict):
    text: str
    source: str
    page: int


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def _pdf_paths(pdf_dir: str) -> list[Path]:
    return sorted(Path(pdf_dir).glob("*.pdf"))


def _embedding_values(response: EmbedContentResponse) -> list[list[float]]:
    if response.embeddings is None:
        raise RuntimeError("Gemini returned no embeddings")

    values: list[list[float]] = []
    for embedding in response.embeddings:
        if embedding.values is None:
            raise RuntimeError("Gemini returned an embedding without values")
        values.append(embedding.values)
    return values


def _embed_chunks(
    gemini_client: genai.Client,
    chunks: list[str],
) -> list[list[float]]:
    embeddings: list[list[float]] = []
    batch_count = (len(chunks) + EMBED_BATCH_SIZE - 1) // EMBED_BATCH_SIZE
    for batch_start in range(0, len(chunks), EMBED_BATCH_SIZE):
        batch = chunks[batch_start : batch_start + EMBED_BATCH_SIZE]
        batch_number = batch_start // EMBED_BATCH_SIZE + 1

        # Har 2 batches (100 chunks) ke baad 62s cooldown taaki 100 RPM limit hit na ho
        if batch_number > 1 and (batch_number - 1) % 2 == 0:
            print("Rate limit cooldown: waiting 62s...")
            time.sleep(62)

        print(f"Embedding batch {batch_number}/{batch_count} ({len(batch)} chunks)")
        while True:
            try:
                response = gemini_client.models.embed_content(
                    model=EMBED_MODEL,
                    contents=cast(ContentListUnion, batch),
                )
                break
            except ClientError as exc:
                if exc.code == 429:
                    print("429 Rate limit hit, retrying in 65s...")
                    time.sleep(65)
                else:
                    raise

        batch_embeddings = _embedding_values(response)
        if len(batch_embeddings) != len(batch):
            raise RuntimeError("Gemini returned an unexpected embedding count")
        embeddings.extend(batch_embeddings)
    return embeddings


def ingest(
    pdf_dir: str = PDF_DIR,
    vector_dir: str = VECTOR_DIR,
) -> int:
    """Extract, embed, and persist PDF page chunks in FAISS."""
    gemini_client = genai.Client(api_key=GEMINI_API_KEY)

    chunks: list[str] = []
    records: list[ChunkRecord] = []
    for pdf_path in _pdf_paths(pdf_dir):
        reader = PdfReader(pdf_path)
        for page_number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            page_chunks = chunk_text(page_text)
            if not page_chunks:
                continue

            chunks.extend(page_chunks)
            records.extend(
                {
                    "text": text,
                    "source": pdf_path.name,
                    "page": page_number,
                }
                for text in page_chunks
            )

    embeddings = _embed_chunks(gemini_client, chunks)
    if not embeddings:
        raise RuntimeError("No PDF chunks found to ingest")

    vectors = np.asarray(embeddings, dtype=np.float32)
    if vectors.ndim != 2:
        raise RuntimeError("Gemini returned invalid embedding dimensions")

    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    output_dir = Path(vector_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(output_dir / INDEX_FILENAME))
    with (output_dir / CHUNKS_FILENAME).open("w", encoding="utf-8") as chunks_file:
        json.dump(records, chunks_file, ensure_ascii=False)

    return len(records)
