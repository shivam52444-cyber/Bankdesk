import argparse

from rag_app import ingest
from rag_app.generator import generate_answer
from rag_app.retriever import retrieve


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
        context = retrieve(args.query)
        answer = generate_answer(args.query, context)
        print(f"Answer:\n{answer}")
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
