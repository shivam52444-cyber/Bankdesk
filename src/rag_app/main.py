import argparse
from time import perf_counter

from rag_app import ingest
from rag_app.generator import generate_answer
from rag_app.retriever import retrieve, retrieve_reranked


def _print_sources(context: list[dict[str, object]]) -> None:
    print("Sources:")
    seen_sources: set[tuple[object, object]] = set()
    source_count = 0
    for item in context:
        source = item.get("source")
        page = item.get("page")
        source_page = (source, page)
        if source is None or page is None or source_page in seen_sources:
            continue
        seen_sources.add(source_page)
        print(f"- {source}, page {page}")
        source_count += 1
    if source_count == 0:
        print("- none")


def _print_section(
    header: str,
    query: str,
    context: list[dict[str, object]],
    latency: float,
    *,
    reranked: bool,
) -> None:
    print(header)
    start = perf_counter()
    answer = generate_answer(query, context)
    generation_latency = perf_counter() - start
    print(f"Answer:\n{answer}")
    _print_sources(context)
    print(f"Latency: {latency + generation_latency:.3f}s")
    if reranked:
        print("Rerank Scores:")
        for item in context:
            score = item.get("rerank_score")
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise TypeError("reranked chunk has invalid rerank_score")
            print(f"- {score:.4f}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RAG application")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--ingest", action="store_true", help="ingest PDFs")
    action.add_argument("--query", metavar="QUESTION", help="answer a question")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.ingest:
        count = ingest.ingest()
        print(f"Ingested chunks: {count}")
    else:
        start = perf_counter()
        context = retrieve(args.query)
        baseline_latency = perf_counter() - start
        _print_section(
            "=== [1] BI-ENCODER ONLY (Baseline) ===",
            args.query,
            context,
            baseline_latency,
            reranked=False,
        )

        start = perf_counter()
        reranked_context = retrieve_reranked(args.query)
        reranked_latency = perf_counter() - start
        _print_section(
            "=== [2] BI-ENCODER + CROSS-ENCODER (Reranked) ===",
            args.query,
            reranked_context,
            reranked_latency,
            reranked=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
