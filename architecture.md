# RAG Application Architecture (FAISS + PDF + Gemini)

## 1. Tech Stack & Models
- SDK: Official `google-genai` (`from google import genai`)
- Embedding Model: `gemini-embedding-001` (via `client.models.embed_content`)
- Reranker Model: `cross-encoder/ms-marco-MiniLM-L-6-v2` (lazy-loaded
  `sentence_transformers.CrossEncoder`)
- Generation Model: `gemini-2.5-flash` (via `client.models.generate_content`)
- Vector DB: FAISS `IndexFlatIP` stored in `vector_store/index.faiss`
- Chunk metadata: JSON list stored in `vector_store/chunks.json`

## 2. Module Responsibilities
- `src/rag_app/config.py`: Load API key from the environment.
  Define `PDF_DIR = "data/"`, `VECTOR_DIR = "vector_store/"`,
  `INDEX_FILENAME = "index.faiss"`, `CHUNKS_FILENAME = "chunks.json"`,
  `EMBED_MODEL = "gemini-embedding-001"`, `GEN_MODEL = "gemini-2.5-flash"`,
  and `RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"`.
- `src/rag_app/ingest.py`: Extract text per page from PDFs in `data/` using `pypdf`,
  split into chunks (`chunk_size=800`, `overlap=150`), generate embeddings in
  batches of 50 using `gemini-embedding-001`, L2-normalize vectors, build a FAISS
  `IndexFlatIP`, and save `index.faiss` plus chunk metadata in `chunks.json`.
- `src/rag_app/retriever.py`: Embed a user query with `gemini-embedding-001`,
  L2-normalize it, load `index.faiss` and `chunks.json`, and search the top-k
  (`k=4`) chunks with metadata. `retrieve_reranked` fetches candidates with
  the bi-encoder and reranks them with the Cross-Encoder.
- `src/rag_app/reranker.py`: Lazily load the Cross-Encoder once, score query/chunk
  pairs, sort descending, and return the requested top-k chunks with a
  `rerank_score` field.
- `src/rag_app/generator.py`: Send retrieved context + question to
  `gemini-2.5-flash` with strict grounding.
- `src/rag_app/main.py`: CLI entrypoint supporting `--ingest` and
  `--query "<question>"`.

## 3. Retrieval Flows
- Baseline: `retrieve(query, k=4)` -> generator.
- Reranked: `retrieve(query, k=15)` -> `rerank(query, chunks, top_k=4)` ->
  generator.
- `--query` runs both flows side-by-side. The baseline uses only the bi-encoder;
  the reranked flow adds Cross-Encoder scoring.

## 4. Rules
- Strict Python type hints on all functions.
- Never use deprecated `google.generativeai`; strictly use `from google import genai`.
