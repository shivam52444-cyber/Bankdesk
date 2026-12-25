import json
import math
import re
from collections import Counter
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
from rag_app.reranker import rerank


def _query_embedding(response: EmbedContentResponse) -> list[float]:
    if response.embeddings is None:
        raise RuntimeError("Gemini returned no embeddings")
    if len(response.embeddings) != 1:
        raise RuntimeError("Gemini returned an unexpected embedding count")

    values = response.embeddings[0].values
    if values is None:
        raise RuntimeError("Gemini returned an embedding without values")
    return values


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.casefold())


def _bm25_search(
    question: str,
    records: list[dict[str, object]],
    top_k: int,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[int, float]]:
    """Lightweight Okapi BM25 lexical search over chunk records."""
    query_tokens = _tokenize(question)
    if not query_tokens or not records:
        return []

    doc_tokens = [_tokenize(str(rec.get("text", ""))) for rec in records]
    doc_lens = [len(tokens) for tokens in doc_tokens]
    avgdl = sum(doc_lens) / len(doc_lens) if doc_lens else 1.0
    total_docs = len(records)

    doc_freqs: Counter[str] = Counter()
    for tokens in doc_tokens:
        for term in set(tokens):
            doc_freqs[term] += 1

    scores: list[tuple[int, float]] = []
    for idx, tokens in enumerate(doc_tokens):
        if not tokens:
            continue
        term_counts = Counter(tokens)
        dl = doc_lens[idx]
        score = 0.0
        for term in query_tokens:
            tf = term_counts[term]
            if tf == 0:
                continue
            df = doc_freqs[term]
            idf = math.log((total_docs - df + 0.5) / (df + 0.5) + 1.0)
            denom = tf + k1 * (1.0 - b + b * (dl / max(avgdl, 1e-9)))
            score += idf * ((tf * (k1 + 1.0)) / denom)
        if score > 0.0:
            scores.append((idx, score))

    scores.sort(key=lambda item: item[1], reverse=True)
    return scores[:top_k]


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


def retrieve_hybrid(
    question: str,
    vector_dir: str = VECTOR_DIR,
    k: int = 4,
    fetch_k: int = 20,
    dense_weight: float = 0.6,
    bm25_weight: float = 0.4,
    rrf_k: int = 60,
) -> list[dict[str, object]]:
    """Combine FAISS dense search and BM25 lexical search via Weighted RRF."""
    if k <= 0 or fetch_k <= 0:
        raise ValueError("k and fetch_k must be positive")

    candidate_k = max(fetch_k, k * 3)
    dense_results = retrieve(question, vector_dir=vector_dir, k=candidate_k)

    chunks_path = Path(vector_dir) / CHUNKS_FILENAME
    with chunks_path.open("r", encoding="utf-8") as chunks_file:
        records: list[dict[str, object]] = json.load(chunks_file)

    bm25_hits = _bm25_search(question, records, top_k=candidate_k)

    # Key: (source, page, text) -> {"record": ..., "rrf_score": float}
    fused: dict[tuple[str, int, str], dict[str, object]] = {}

    for rank, item in enumerate(dense_results, start=1):
        key = (str(item["source"]), int(item["page"]), str(item["text"]))
        fused[key] = {
            "text": item["text"],
            "source": item["source"],
            "page": item["page"],
            "score": dense_weight / (rrf_k + rank),
        }

    for rank, (rec_idx, _bm25_score) in enumerate(bm25_hits, start=1):
        record = records[rec_idx]
        key = (str(record["source"]), int(record["page"]), str(record["text"]))
        rrf_contrib = bm25_weight / (rrf_k + rank)
        if key in fused:
            fused[key]["score"] = float(fused[key]["score"]) + rrf_contrib
        else:
            fused[key] = {
                "text": record["text"],
                "source": record["source"],
                "page": record["page"],
                "score": rrf_contrib,
            }

    ranked = sorted(
        fused.values(),
        key=lambda item: float(item["score"]),
        reverse=True,
    )
    return ranked[:k]


def retrieve_reranked(
    question: str,
    k: int = 4,
    fetch_k: int = 15,
) -> list[dict[str, object]]:
    """Retrieve candidates with the bi-encoder and rerank them."""
    if (
        isinstance(k, bool)
        or not isinstance(k, int)
        or isinstance(fetch_k, bool)
        or not isinstance(fetch_k, int)
    ):
        raise TypeError("k and fetch_k must be integers")
    if k <= 0 or fetch_k <= 0:
        raise ValueError("k and fetch_k must be positive")
    if fetch_k < k:
        raise ValueError("fetch_k must be greater than or equal to k")
    candidates = retrieve(question, k=fetch_k)
    return rerank(question, candidates, top_k=k)


def retrieve_hybrid_reranked(
    question: str,
    vector_dir: str = VECTOR_DIR,
    k: int = 4,
    fetch_k: int = 20,
    dense_weight: float = 0.6,
    bm25_weight: float = 0.4,
) -> list[dict[str, object]]:
    """Retrieve candidates with Hybrid (FAISS + BM25 RRF) and Cross-Encoder rerank."""
    candidates = retrieve_hybrid(
        question,
        vector_dir=vector_dir,
        k=fetch_k,
        fetch_k=fetch_k,
        dense_weight=dense_weight,
        bm25_weight=bm25_weight,
    )
    return rerank(question, candidates, top_k=k)

HINGLISH_MARKERS = frozenset(
    {
        "kya",
        "kaise",
        "kab",
        "kaun",
        "kitna",
        "kitne",
        "kitni",
        "hai",
        "hain",
        "hota",
        "hoti",
        "hote",
        "karna",
        "karti",
        "karte",
        "leta",
        "leti",
        "lete",
        "dega",
        "dena",
        "wala",
        "wali",
        "wale",
        "batao",
        "samjhao",
        "matlab",
        "kyun",
        "ka",
        "ki",
        "ke",
        "mein",
        "se",
        "ko",
        "par",
    }
)


def _needs_query_rewrite(question: str) -> bool:
    """Detect Devanagari script or common Hinglish tokens without an API call."""
    if re.search(r"[\u0900-\u097F]", question):
        return True
    tokens = set(_tokenize(question))
    return bool(tokens & HINGLISH_MARKERS)


def rewrite_query_for_retrieval(question: str) -> str:
    """Translate/normalize Hinglish or Hindi queries into formal English search queries."""
    if not _needs_query_rewrite(question):
        return question

    from rag_app.config import GEN_MODEL

    prompt = (
        "Convert the following Hindi/Hinglish banking/regulatory question into a "
        "clear, formal English search query for retrieving passages from RBI KYC Master Directions. "
        "Preserve all technical acronyms (like RBI, KYC, OVD, CKYCR, Aadhaar, FPI, NPO). "
        "Output ONLY the rewritten English search query, nothing else.\n\n"
        f"Question: {question}"
    )
    gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    response = gemini_client.models.generate_content(
        model=GEN_MODEL,
        contents=prompt,
    )
    rewritten = (response.text or "").strip()
    return rewritten if rewritten else question


def retrieve_rewritten_reranked(
    question: str,
    vector_dir: str = VECTOR_DIR,
    k: int = 5,
    fetch_k: int = 20,
) -> list[dict[str, object]]:
    """Normalize Hinglish/Hindi queries to English, retrieve via FAISS, and Cross-Encoder rerank."""
    search_query = rewrite_query_for_retrieval(question)
    candidates = retrieve(search_query, vector_dir=vector_dir, k=max(fetch_k, k * 3))
    return rerank(search_query, candidates, top_k=k)
