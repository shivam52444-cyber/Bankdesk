import os

from dotenv import load_dotenv


def _load_api_key() -> str:
    load_dotenv(override=True)
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    return api_key


GEMINI_API_KEY: str = _load_api_key()
PDF_DIR: str = "data/"
VECTOR_DIR: str = "vector_store/"
INDEX_FILENAME: str = "index.faiss"
CHUNKS_FILENAME: str = "chunks.json"
EMBED_MODEL: str = "gemini-embedding-001"
GEN_MODEL: str = "gemini-3.5-flash-lite"
RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
