from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import time
from pathlib import Path
from typing import TypedDict, cast

import httpcore2
import httpx2
import numpy as np
from google import genai
from google.genai.errors import ClientError, ServerError
from ragas.dataset_schema import (
    EvaluationDataset,
    MultiTurnSample,
    SingleTurnSample,
)
from ragas.embeddings import GoogleEmbeddings
from ragas.metrics.collections import BaseMetric, ExactMatch, SemanticSimilarity
from ragas.metrics.result import MetricResult

EXPECTED_SCHEMA = frozenset(
    {"id", "category", "question", "expected_answer", "expected_pages"}
)
EXPECTED_CATEGORIES = frozenset(
    {
        "direct_factual",
        "multi_hop",
        "unanswerable",
        "edge_numbers_tables",
        "edge_hinglish_hindi",
        "edge_ambiguous",
    }
)


class PageRef(TypedDict):
    source: str
    page: int


class GoldenCase(TypedDict):
    id: str
    category: str
    question: str
    expected_answer: str
    expected_pages: list[PageRef]


class ChunkRecord(TypedDict):
    text: str
    source: str
    page: int


class DatasetScores(TypedDict):
    exact_match: float
    semantic_similarity: float
    semantic_context_precision: float
    explicit_correctness: float
    explicit_groundedness: float


class RetrievalMetrics(TypedDict):
    page_recall_at_k: float
    page_precision_at_k: float
    context_precision_at_k: float
    ndcg_at_k: float


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = Path(__file__).with_name("golden_dataset.json")
DEFAULT_CHUNKS = PROJECT_ROOT / "vector_store" / "chunks.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "rag_eval_output.json"


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def _page_id(page: PageRef) -> str:
    return f"{page['source']}:{page['page']}"


def _context_id(chunk_index: int, chunk: ChunkRecord) -> str:
    return f"{chunk['source']}:{chunk['page']}:{chunk_index}"


def _context_id_for_retrieved_chunk(
    retrieved_chunk: dict[str, object],
    chunks: list[ChunkRecord],
) -> str:
    text = retrieved_chunk.get("text")
    source = retrieved_chunk.get("source")
    page = retrieved_chunk.get("page")
    if not isinstance(text, str) or not text:
        raise TypeError("retrieved chunk has invalid text")
    if not isinstance(source, str) or not source:
        raise TypeError("retrieved chunk has invalid source")
    if isinstance(page, bool) or not isinstance(page, int) or page <= 0:
        raise TypeError("retrieved chunk has invalid page")

    for index, chunk in enumerate(chunks):
        if (
            chunk["text"] == text
            and chunk["source"] == source
            and chunk["page"] == page
        ):
            return _context_id(index, chunk)
    raise ValueError(
        f"retrieved chunk not found in chunks.json: {source}:{page}:{text[:40]!r}"
    )


def _page_id_from_context(context_id: str) -> str:
    return context_id.rsplit(":", 1)[0]


def _validate_page_ref(raw: object, case_index: int) -> PageRef:
    if not isinstance(raw, dict):
        raise TypeError(f"case {case_index} expected_pages item must be an object")
    if frozenset(raw) != frozenset({"source", "page"}):
        raise ValueError(f"case {case_index} expected_pages item has an invalid schema")
    source = raw["source"]
    page = raw["page"]
    if not isinstance(source, str) or not source:
        raise TypeError(f"case {case_index} has an invalid source")
    if isinstance(page, bool) or not isinstance(page, int) or page <= 0:
        raise TypeError(f"case {case_index} has an invalid page")
    return {"source": source, "page": page}


def load_cases(dataset_path: Path) -> list[GoldenCase]:
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or len(raw) < 30:
        raise ValueError("golden dataset must contain at least 30 cases")

    cases: list[GoldenCase] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise TypeError(f"case {index} must be an object")
        if frozenset(item) != EXPECTED_SCHEMA:
            raise ValueError(f"case {index} does not match the approved schema")

        string_fields = ("id", "category", "question", "expected_answer")
        if not all(isinstance(item[field], str) for field in string_fields):
            raise TypeError(f"case {index} has a non-string field")
        if not all(item[field] for field in string_fields):
            raise ValueError(f"case {index} has an empty string field")

        category = cast(str, item["category"])
        if category not in EXPECTED_CATEGORIES:
            raise ValueError(f"case {index} has an unsupported category {category!r}")

        pages_raw = item["expected_pages"]
        if not isinstance(pages_raw, list):
            raise TypeError(f"case {index} expected_pages must be a list")
        pages = [_validate_page_ref(page, index) for page in pages_raw]
        page_ids = {_page_id(page) for page in pages}
        if len(page_ids) != len(pages):
            raise ValueError(f"case {index} has duplicate expected_pages")

        answer = cast(str, item["expected_answer"])
        if category == "unanswerable":
            if answer != "I don't know" or pages:
                raise ValueError(
                    f"case {index} unanswerable case must have "
                    "expected_answer 'I don't know' and no pages"
                )
        elif not pages:
            raise ValueError(f"case {index} answerable case has no expected_pages")

        case_id = cast(str, item["id"])
        if case_id in seen_ids:
            raise ValueError(f"case {index} has duplicate id {case_id!r}")
        seen_ids.add(case_id)
        cases.append(
            {
                "id": case_id,
                "category": category,
                "question": cast(str, item["question"]),
                "expected_answer": answer,
                "expected_pages": pages,
            }
        )

    categories = {case["category"] for case in cases}
    if categories != EXPECTED_CATEGORIES:
        missing = sorted(EXPECTED_CATEGORIES - categories)
        raise ValueError(f"golden dataset is missing categories: {missing}")
    return cases


def load_chunks(chunks_path: Path) -> list[ChunkRecord]:
    raw = json.loads(chunks_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise TypeError("chunks.json must contain a list")

    chunks: list[ChunkRecord] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise TypeError(f"chunk {index} must be an object")
        if frozenset(item) != frozenset({"text", "source", "page"}):
            raise ValueError(f"chunk {index} does not match the approved schema")
        text = item["text"]
        source = item["source"]
        page = item["page"]
        if not isinstance(text, str) or not text:
            raise TypeError(f"chunk {index} has invalid text")
        if not isinstance(source, str) or not source:
            raise TypeError(f"chunk {index} has invalid source")
        if isinstance(page, bool) or not isinstance(page, int) or page <= 0:
            raise TypeError(f"chunk {index} has invalid page")
        chunks.append({"text": text, "source": source, "page": page})
    return chunks


def validate_cases_against_chunks(
    cases: list[GoldenCase],
    chunks: list[ChunkRecord],
) -> None:
    available_pairs = {(chunk["source"], chunk["page"]) for chunk in chunks}
    for case in cases:
        if case["category"] == "unanswerable":
            continue
        pair_set = {(page["source"], page["page"]) for page in case["expected_pages"]}
        missing_pairs = pair_set - available_pairs
        if missing_pairs:
            raise ValueError(
                f"{case['id']}: expected source/page pairs not in chunks: "
                f"{sorted(missing_pairs)}"
            )

        page_text = " ".join(
            chunk["text"]
            for page in case["expected_pages"]
            for chunk in chunks
            if (chunk["source"], chunk["page"]) == (page["source"], page["page"])
        )
        normalized_page_text = _normalize(page_text)
        answer_parts = case["expected_answer"].split(" | ")
        if not all(_normalize(part) in normalized_page_text for part in answer_parts):
            raise ValueError(
                f"{case['id']}: expected_answer is not derived from expected pages"
            )

def build_evaluation_dataset(
    cases: list[GoldenCase],
    chunks: list[ChunkRecord],
    *,
    execute_rag: bool = False,
    k: int = 4,
    mode: str = "baseline",
) -> EvaluationDataset:
    if mode not in {"baseline", "reranked", "hybrid", "rewritten"}:
        raise ValueError(
            "mode must be 'baseline', 'reranked', 'hybrid', or 'rewritten'"
        )
    if execute_rag:
        from rag_app import generator, retriever
    else:
        generator = None
        retriever = None

    samples: list[SingleTurnSample | MultiTurnSample] = []
    for idx, case in enumerate(cases, start=1):
        expected_pair_set = {
            (page["source"], page["page"]) for page in case["expected_pages"]
        }
        context_records = [
            (index, chunk)
            for index, chunk in enumerate(chunks)
            if (chunk["source"], chunk["page"]) in expected_pair_set
        ]
        contexts = [chunk["text"] for _, chunk in context_records]
        context_ids = [_context_id(index, chunk) for index, chunk in context_records]
        if execute_rag:
            assert retriever is not None
            assert generator is not None
            print(f"[{idx}/{len(cases)}] ({mode}) Running: {case['id']}")
            while True:
                try:
                    if mode == "reranked":
                        actual_context = retriever.retrieve_reranked(
                            case["question"],
                            k=k,
                        )
                    elif mode == "hybrid":
                        actual_context = retriever.retrieve_hybrid_reranked(
                            case["question"],
                            k=k,
                        )
                    elif mode == "rewritten":
                        actual_context = retriever.retrieve_rewritten_reranked(
                            case["question"],
                            k=k,
                        )
                    else:
                        actual_context = retriever.retrieve(case["question"], k=k)
                    response = generator.generate_answer(
                        case["question"], actual_context
                    )
                    break
                except ClientError as exc:
                    if exc.code == 429:
                        print("Rate limit (15 RPM) hit. Waiting 60s...")
                        time.sleep(60)
                    else:
                        raise
                except (
                    ServerError,
                    OSError,
                    TimeoutError,
                    httpcore2.NetworkError,
                    httpx2.HTTPError,
                ) as exc:
                    print(
                        f"Network/Server hiccup ({type(exc).__name__}). Retrying in 10s..."
                    )
                    time.sleep(10)

            time.sleep(5)
            retrieved_contexts = [
                cast(str, chunk.get("text")) for chunk in actual_context
            ]
            retrieved_context_ids = [
                _context_id_for_retrieved_chunk(chunk, chunks)
                for chunk in actual_context
            ]
        else:
            retrieved_contexts = contexts
            retrieved_context_ids = context_ids
            response = case["expected_answer"]
        samples.append(
            SingleTurnSample(
                user_input=case["question"],
                retrieved_contexts=retrieved_contexts,
                reference_contexts=contexts,
                retrieved_context_ids=retrieved_context_ids,
                reference_context_ids=context_ids,
                response=response,
                reference=case["expected_answer"],
            )
        )
    return EvaluationDataset(samples=samples)


class ExplicitCorrectnessJudge(BaseMetric):
    def __init__(self) -> None:
        super().__init__(name="explicit_correctness")

    async def ascore(
        self,
        reference: str,
        response: str,
    ) -> MetricResult:
        score = float(_normalize(reference) == _normalize(response))
        return MetricResult(value=score)


class ExplicitGroundednessJudge(BaseMetric):
    def __init__(self) -> None:
        super().__init__(name="explicit_groundedness")

    async def ascore(
        self,
        response: str,
        retrieved_contexts: list[str],
    ) -> MetricResult:
        normalized_response = _normalize(response)
        normalized_context = _normalize(" ".join(retrieved_contexts))
        if normalized_response == "i don't know":
            score = float(not normalized_context)
        else:
            answer_parts = [_normalize(part) for part in response.split(" | ")]
            score = float(
                bool(normalized_context)
                and all(part in normalized_context for part in answer_parts)
            )
        return MetricResult(value=score)


def _compute_semantic_context_precision(
    gemini_client: genai.Client,
    reference: str,
    retrieved_contexts: list[str],
    threshold: float = 0.72,
) -> float:
    from rag_app import config

    if not retrieved_contexts:
        return 1.0 if _normalize(reference) == "i don't know" else 0.0
    if _normalize(reference) == "i don't know":
        return 0.0

    texts = [reference, *retrieved_contexts]
    response = gemini_client.models.embed_content(
        model=config.EMBED_MODEL,
        contents=texts,
    )
    if not response.embeddings or len(response.embeddings) != len(texts):
        return 0.0

    vecs = np.asarray([e.values for e in response.embeddings], dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = vecs / np.maximum(norms, 1e-12)

    ref_vec = vecs[0]
    chunk_vecs = vecs[1:]
    sims = chunk_vecs @ ref_vec

    relevant_seen = 0
    ap_sum = 0.0
    for rank, sim in enumerate(sims, start=1):
        if float(sim) >= threshold:
            relevant_seen += 1
            ap_sum += relevant_seen / rank

    return ap_sum / relevant_seen if relevant_seen > 0 else 0.0


async def _score_dataset(dataset: EvaluationDataset) -> DatasetScores:
    from rag_app import config

    gemini_client = genai.Client(api_key=config._load_api_key())
    embeddings = GoogleEmbeddings(client=gemini_client, model=config.EMBED_MODEL)

    exact_match = ExactMatch()
    semantic_sim = SemanticSimilarity(embeddings=embeddings)
    correctness = ExplicitCorrectnessJudge()
    groundedness = ExplicitGroundednessJudge()
    samples = cast(list[SingleTurnSample], dataset.samples)

    async def score_sample(
        sample: SingleTurnSample,
    ) -> tuple[float, float, float, float, float]:
        response = sample.response or ""
        reference = sample.reference or ""
        contexts = sample.retrieved_contexts or []

        while True:
            try:
                semantic_result = await semantic_sim.ascore(
                    response=response, reference=reference
                )
                sem_ctx_prec = await asyncio.to_thread(
                    _compute_semantic_context_precision,
                    gemini_client,
                    reference,
                    contexts,
                )
                break
            except ClientError as exc:
                if exc.code == 429:
                    print("Embedding rate limit hit during scoring. Waiting 60s...")
                    await asyncio.sleep(60)
                else:
                    raise
            except (
                ServerError,
                OSError,
                TimeoutError,
                httpcore2.NetworkError,
                httpx2.HTTPError,
            ) as exc:
                print(
                    f"Scoring network hiccup ({type(exc).__name__}). Retrying in 10s..."
                )
                await asyncio.sleep(10)

        exact_result, correctness_result, groundedness_result = await asyncio.gather(
            exact_match.ascore(response=response, reference=reference),
            correctness.ascore(response=response, reference=reference),
            groundedness.ascore(
                response=response,
                retrieved_contexts=contexts,
            ),
        )
        return (
            float(exact_result.value),
            float(semantic_result.value),
            float(sem_ctx_prec),
            float(correctness_result.value),
            float(groundedness_result.value),
        )

    if not samples:
        raise ValueError("evaluation dataset contains no samples")

    print("Scoring samples (including SemanticSimilarity & SemanticContextPrecision)...")
    results: list[tuple[float, float, float, float, float]] = []
    for idx, sample in enumerate(samples, start=1):
        print(f"Scoring [{idx}/{len(samples)}]")
        results.append(await score_sample(sample))
        await asyncio.sleep(2)

    count = len(results)
    return {
        "exact_match": sum(result[0] for result in results) / count,
        "semantic_similarity": sum(result[1] for result in results) / count,
        "semantic_context_precision": sum(result[2] for result in results) / count,
        "explicit_correctness": sum(result[3] for result in results) / count,
        "explicit_groundedness": sum(result[4] for result in results) / count,
    }


def evaluate_dataset(dataset: EvaluationDataset) -> DatasetScores:
    return asyncio.run(_score_dataset(dataset))


def _unique_preserving_order(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _context_precision(
    retrieved_context_ids: list[str],
    reference_context_ids: set[str],
) -> float:
    relevant_seen = 0
    average_precision_sum = 0.0
    for rank, context_id in enumerate(retrieved_context_ids, start=1):
        if context_id in reference_context_ids:
            relevant_seen += 1
            average_precision_sum += relevant_seen / rank
    if not reference_context_ids:
        return 1.0 if not retrieved_context_ids else 0.0
    return average_precision_sum / len(reference_context_ids)


def _ndcg(
    retrieved_page_ids: list[str],
    reference_page_ids: set[str],
    k: int,
) -> float:
    if not reference_page_ids:
        return 1.0 if not retrieved_page_ids else 0.0
    dcg = sum(
        (1.0 if page_id in reference_page_ids else 0.0) / math.log2(rank + 1)
        for rank, page_id in enumerate(retrieved_page_ids[:k], start=1)
    )
    ideal_count = min(len(reference_page_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return dcg / idcg


def evaluate_retrieval(
    dataset: EvaluationDataset,
    cases: list[GoldenCase],
    k: int,
) -> RetrievalMetrics:
    if k <= 0:
        raise ValueError("k must be positive")
    samples = cast(list[SingleTurnSample], dataset.samples)
    if len(samples) != len(cases):
        raise ValueError("evaluation dataset and golden cases have different lengths")

    page_recall_sum = 0.0
    page_precision_sum = 0.0
    context_precision_sum = 0.0
    ndcg_sum = 0.0
    for case, sample in zip(cases, samples, strict=True):
        expected_page_ids = {_page_id(page) for page in case["expected_pages"]}
        retrieved_context_ids = (sample.retrieved_context_ids or [])[:k]
        retrieved_page_ids = _unique_preserving_order(
            [_page_id_from_context(context_id) for context_id in retrieved_context_ids]
        )
        relevant_pages = set(retrieved_page_ids) & expected_page_ids
        if expected_page_ids:
            page_recall_sum += len(relevant_pages) / len(expected_page_ids)
            page_precision_sum += len(relevant_pages) / k
        else:
            page_recall_sum += 1.0 if not retrieved_page_ids else 0.0
            page_precision_sum += 1.0 if not retrieved_page_ids else 0.0

        reference_context_ids = set(sample.reference_context_ids or [])
        context_precision_sum += _context_precision(
            retrieved_context_ids,
            reference_context_ids,
        )
        ndcg_sum += _ndcg(retrieved_page_ids, expected_page_ids, k)

    case_count = len(cases)
    if not case_count:
        raise ValueError("evaluation dataset contains no samples")
    return {
        "page_recall_at_k": page_recall_sum / case_count,
        "page_precision_at_k": page_precision_sum / case_count,
        "context_precision_at_k": context_precision_sum / case_count,
        "ndcg_at_k": ndcg_sum / case_count,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate the golden RAG dataset")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--execute-rag",
        action="store_true",
        help="retrieve and generate answers with the live RAG application",
    )
    parser.add_argument(
        "--mode",
        choices=("baseline", "reranked",'hybrid','rewritten', "compare"),
        help="live retrieval mode (default: dry run)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    cases = load_cases(args.dataset)
    chunks = load_chunks(args.chunks)
    validate_cases_against_chunks(cases, chunks)
    mode = args.mode
    if args.execute_rag and mode is None:
        mode = "baseline"
    if mode == "compare":
        modes = ("baseline", "reranked")
    elif mode in {"baseline", "reranked", "hybrid","rewritten"}:
        modes = (mode,)
    else:
        modes = ("baseline",)

    results: dict[str, dict[str, object]] = {}
    for result_mode in modes:
        dataset = build_evaluation_dataset(
            cases,
            chunks,
            execute_rag=mode is not None,
            k=args.k,
            mode=result_mode,
        )
        results[result_mode] = {
            "ragas_metrics": evaluate_dataset(dataset),
            "retrieval_metrics": evaluate_retrieval(dataset, cases, k=args.k),
        }

    output: dict[str, object] = {
        "dataset": str(args.dataset),
        "chunks": str(args.chunks),
        "k": args.k,
        "case_count": len(cases),
        "mode": mode or "dry-run",
    }
    if mode == "compare":
        baseline = results["baseline"]
        reranked = results["reranked"]
        baseline_ragas = cast(DatasetScores, baseline["ragas_metrics"])
        reranked_ragas = cast(DatasetScores, reranked["ragas_metrics"])
        baseline_retrieval = cast(
            RetrievalMetrics,
            baseline["retrieval_metrics"],
        )
        reranked_retrieval = cast(
            RetrievalMetrics,
            reranked["retrieval_metrics"],
        )
        output["baseline"] = baseline
        output["reranked"] = reranked
        output["deltas"] = {
            "ragas_metrics": {
                metric: reranked_ragas[metric] - baseline_ragas[metric]
                for metric in baseline_ragas
            },
            "retrieval_metrics": {
                metric: reranked_retrieval[metric] - baseline_retrieval[metric]
                for metric in baseline_retrieval
            },
        }
    else:
        output.update(results[modes[0]])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0






if __name__ == "__main__":
    raise SystemExit(main())
