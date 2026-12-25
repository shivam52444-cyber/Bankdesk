import json
import sys
from pathlib import Path
from types import ModuleType

sys.path.insert(
    0,
    str(Path(__file__).parent.parent.joinpath("src")),
)
from unittest.mock import Mock, mock_open

import numpy as np
import pytest

from rag_app import config, generator, ingest, main, reranker, retriever

sys.path.insert(0, str(Path(__file__).parent))
import eval_rag


def test_chunk_text_uses_overlap() -> None:
    text = "abcdefghij"

    chunks = ingest.chunk_text(text, chunk_size=6, overlap=2)

    assert chunks == ["abcdef", "efghij"]


def test_embed_chunks_batches_at_50(capsys: pytest.CaptureFixture[str]) -> None:
    first_response = Mock(embeddings=[Mock(values=[0.1]) for _ in range(50)])
    second_response = Mock(embeddings=[Mock(values=[0.2])])
    models = Mock()
    models.embed_content.side_effect = [first_response, second_response]
    gemini_client = Mock(models=models)

    embeddings = ingest._embed_chunks(gemini_client, [str(i) for i in range(51)])

    assert len(embeddings) == 51
    assert models.embed_content.call_count == 2
    assert models.embed_content.call_args_list[0].kwargs["contents"] == [
        str(i) for i in range(50)
    ]
    assert models.embed_content.call_args_list[1].kwargs["contents"] == ["50"]
    assert capsys.readouterr().out == (
        "Embedding batch 1/2 (50 chunks)\nEmbedding batch 2/2 (1 chunks)\n"
    )


def test_load_api_key_raises_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "load_dotenv", lambda: None)
    monkeypatch.setattr(config.os, "getenv", lambda _name: None)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        config._load_api_key()


def test_ingest_embeds_and_saves_page_chunks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    page = Mock()
    page.extract_text.return_value = "x" * 850
    reader = Mock()
    reader.pages = [page]
    monkeypatch.setattr(ingest, "PdfReader", lambda _path: reader)
    monkeypatch.setattr(
        ingest,
        "_pdf_paths",
        lambda _pdf_dir: [Path("data/report.pdf")],
    )

    embedding_response = Mock()
    embedding_response.embeddings = [
        Mock(values=[0.1, 0.2]),
        Mock(values=[0.3, 0.4]),
    ]
    models = Mock()
    models.embed_content.return_value = embedding_response
    gemini_client = Mock()
    gemini_client.models = models
    monkeypatch.setattr(
        ingest.genai,
        "Client",
        lambda api_key: gemini_client,
    )

    index = Mock()
    index_factory = Mock(return_value=index)
    monkeypatch.setattr(ingest.faiss, "IndexFlatIP", index_factory)
    monkeypatch.setattr(ingest.faiss, "normalize_L2", Mock())
    write_index = Mock()
    monkeypatch.setattr(ingest.faiss, "write_index", write_index)

    vector_dir = tmp_path / "vector_store"
    count = ingest.ingest(pdf_dir="data/", vector_dir=str(vector_dir))

    assert count == 2
    models.embed_content.assert_called_once_with(
        model=config.EMBED_MODEL,
        contents=["x" * 800, "x" * 200],
    )
    index_factory.assert_called_once_with(2)
    index.add.assert_called_once()
    write_index.assert_called_once_with(
        index,
        str(vector_dir / "index.faiss"),
    )
    assert (vector_dir / "chunks.json").exists()
    assert json.loads((vector_dir / "chunks.json").read_text()) == [
        {"text": "x" * 800, "source": "report.pdf", "page": 1},
        {"text": "x" * 200, "source": "report.pdf", "page": 1},
    ]


def test_retrieve_embeds_query_and_searches_faiss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedding_response = Mock()
    embedding_response.embeddings = [Mock(values=[0.1, 0.2])]
    models = Mock()
    models.embed_content.return_value = embedding_response
    gemini_client = Mock()
    gemini_client.models = models
    monkeypatch.setattr(
        retriever.genai,
        "Client",
        lambda api_key: gemini_client,
    )

    index = Mock()
    index.search.return_value = (
        np.array([[0.25]], dtype=np.float32),
        np.array([[0]], dtype=np.int64),
    )
    read_index = Mock(return_value=index)
    monkeypatch.setattr(retriever.faiss, "read_index", read_index)
    monkeypatch.setattr(retriever.faiss, "normalize_L2", Mock())
    monkeypatch.setattr(
        retriever.json,
        "load",
        Mock(
            return_value=[{"text": "document text", "source": "report.pdf", "page": 3}]
        ),
    )
    monkeypatch.setattr(retriever.Path, "open", mock_open())

    result = retriever.retrieve("What is in the report?", vector_dir="db", k=4)

    models.embed_content.assert_called_once_with(
        model=config.EMBED_MODEL,
        contents="What is in the report?",
    )
    read_index.assert_called_once_with(str(Path("db") / "index.faiss"))
    index.search.assert_called_once()
    assert result == [
        {
            "text": "document text",
            "source": "report.pdf",
            "page": 3,
            "score": 0.25,
        }
    ]


def test_retrieve_rejects_missing_embeddings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedding_response = Mock()
    embedding_response.embeddings = None
    models = Mock()
    models.embed_content.return_value = embedding_response
    gemini_client = Mock()
    gemini_client.models = models
    monkeypatch.setattr(
        retriever.genai,
        "Client",
        lambda api_key: gemini_client,
    )

    with pytest.raises(RuntimeError, match="no embeddings"):
        retriever.retrieve("question")


def test_reranker_lazy_loads_and_caches_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cross_encoder = Mock()
    cross_encoder.return_value.predict.return_value = [0.5]
    sentence_transformers = ModuleType("sentence_transformers")
    sentence_transformers.CrossEncoder = cross_encoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", sentence_transformers)
    reranker._load_model.cache_clear()

    first = reranker._load_model()
    second = reranker._load_model()

    assert first is second
    cross_encoder.assert_called_once_with(config.RERANKER_MODEL)


def test_rerank_sorts_descending_and_does_not_mutate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = Mock()
    model.predict.return_value = [0.1, 0.9, 0.4]
    monkeypatch.setattr(reranker, "_load_model", Mock(return_value=model))
    chunks = [
        {"text": "first", "source": "a.pdf", "page": 1},
        {"text": "second", "source": "a.pdf", "page": 2},
        {"text": "third", "source": "a.pdf", "page": 3},
    ]
    original = [chunk.copy() for chunk in chunks]

    result = reranker.rerank("question", chunks, top_k=2)

    assert chunks == original
    assert [chunk["text"] for chunk in result] == ["second", "third"]
    assert [chunk["rerank_score"] for chunk in result] == [0.9, 0.4]
    model.predict.assert_called_once_with(
        [["question", "first"], ["question", "second"], ["question", "third"]]
    )


def test_retrieve_reranked_fetches_and_reranks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidates = [{"text": "candidate"}]
    retrieve_mock = Mock(return_value=candidates)
    rerank_mock = Mock(return_value=[{"text": "candidate", "rerank_score": 0.8}])
    monkeypatch.setattr(retriever, "retrieve", retrieve_mock)
    monkeypatch.setattr(retriever, "rerank", rerank_mock)

    result = retriever.retrieve_reranked("question", k=3, fetch_k=10)

    assert result == [{"text": "candidate", "rerank_score": 0.8}]
    retrieve_mock.assert_called_once_with("question", k=10)
    rerank_mock.assert_called_once_with("question", candidates, top_k=3)


def test_generate_answer_uses_grounding_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = Mock()
    response.text = "Grounded answer"
    models = Mock()
    models.generate_content.return_value = response
    gemini_client = Mock()
    gemini_client.models = models
    monkeypatch.setattr(
        generator.genai,
        "Client",
        lambda api_key: gemini_client,
    )

    answer = generator.generate_answer(
        "What is the answer?",
        [{"text": "The answer is 42.", "source": "report.pdf", "page": 7}],
    )

    assert answer == "Grounded answer"
    models.generate_content.assert_called_once()
    call = models.generate_content.call_args
    assert call.kwargs["model"] == config.GEN_MODEL
    prompt = call.kwargs["contents"]
    assert "Answer ONLY from the supplied context" in prompt
    assert "I don't know" in prompt
    assert "The answer is 42." in prompt
    assert "source=report.pdf" in prompt
    assert "page=7" in prompt


def test_generate_answer_rejects_missing_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = Mock()
    response.text = None
    models = Mock()
    models.generate_content.return_value = response
    gemini_client = Mock()
    gemini_client.models = models
    monkeypatch.setattr(
        generator.genai,
        "Client",
        lambda api_key: gemini_client,
    )

    with pytest.raises(RuntimeError, match="no response text"):
        generator.generate_answer("question", [])


def test_main_ingest_routes_to_ingest(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ingest_mock = Mock(return_value=3)
    monkeypatch.setattr(main.ingest, "ingest", ingest_mock)

    assert main.main(["--ingest"]) == 0
    ingest_mock.assert_called_once_with()
    assert capsys.readouterr().out == "Ingested chunks: 3\n"


def test_main_query_runs_baseline_and_reranked(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    baseline = [{"text": "baseline", "source": "base.pdf", "page": 1}]
    reranked = [
        {
            "text": "reranked",
            "source": "rerank.pdf",
            "page": 2,
            "rerank_score": 0.75,
        }
    ]
    retrieve_mock = Mock(return_value=baseline)
    retrieve_reranked_mock = Mock(return_value=reranked)
    generate_mock = Mock(side_effect=["baseline answer", "reranked answer"])
    clock = iter([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    monkeypatch.setattr(main, "retrieve", retrieve_mock)
    monkeypatch.setattr(main, "retrieve_reranked", retrieve_reranked_mock)
    monkeypatch.setattr(main, "generate_answer", generate_mock)
    monkeypatch.setattr(main, "perf_counter", lambda: next(clock))

    assert main.main(["--query", "question"]) == 0

    retrieve_mock.assert_called_once_with("question")
    retrieve_reranked_mock.assert_called_once_with("question")
    assert generate_mock.call_args_list[0].args == ("question", baseline)
    assert generate_mock.call_args_list[1].args == ("question", reranked)
    assert capsys.readouterr().out == (
        "=== [1] BI-ENCODER ONLY (Baseline) ===\n"
        "Answer:\nbaseline answer\n"
        "Sources:\n- base.pdf, page 1\n"
        "Latency: 2.000s\n"
        "=== [2] BI-ENCODER + CROSS-ENCODER (Reranked) ===\n"
        "Answer:\nreranked answer\n"
        "Sources:\n- rerank.pdf, page 2\n"
        "Latency: 2.000s\n"
        "Rerank Scores:\n- 0.7500\n"
    )


def test_main_query_prints_deduplicated_sources(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    context = [
        {"text": "first", "source": "report.pdf", "page": 3},
        {"text": "second", "source": "report.pdf", "page": 3},
        {"text": "third", "source": "other.pdf", "page": 7},
    ]
    monkeypatch.setattr(main, "retrieve", Mock(return_value=context))
    monkeypatch.setattr(main, "retrieve_reranked", Mock(return_value=[]))
    monkeypatch.setattr(main, "generate_answer", Mock(return_value="answer"))

    assert main.main(["--query", "question"]) == 0

    output = capsys.readouterr().out
    assert output.count("- report.pdf, page 3") == 1
    assert output.count("- other.pdf, page 7") == 1


def test_eval_compare_routes_both_live_modes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(eval_rag, "load_cases", Mock(return_value=[]))
    monkeypatch.setattr(eval_rag, "load_chunks", Mock(return_value=[]))
    monkeypatch.setattr(eval_rag, "validate_cases_against_chunks", Mock())
    build_mock = Mock(return_value=Mock())
    monkeypatch.setattr(eval_rag, "build_evaluation_dataset", build_mock)
    monkeypatch.setattr(
        eval_rag,
        "evaluate_dataset",
        Mock(
            return_value={
                "exact_match": 0.5,
                "semantic_similarity": 0.6,
                "explicit_correctness": 0.7,
                "explicit_groundedness": 0.8,
            }
        ),
    )
    monkeypatch.setattr(
        eval_rag,
        "evaluate_retrieval",
        Mock(
            return_value={
                "page_recall_at_k": 0.5,
                "page_precision_at_k": 0.6,
                "context_precision_at_k": 0.7,
                "ndcg_at_k": 0.8,
            }
        ),
    )
    output = tmp_path / "output.json"

    assert (
        eval_rag.main(
            ["--execute-rag", "--mode", "compare", "--output", str(output)]
        )
        == 0
    )

    assert [call.kwargs["mode"] for call in build_mock.call_args_list] == [
        "baseline",
        "reranked",
    ]
    assert all(call.kwargs["execute_rag"] for call in build_mock.call_args_list)

