# RAG Application Architecture (ChromaDB + PDF + Gemini)

## 1. Tech Stack & Models
- SDK: Official `google-genai` (`from google import genai`)
- Embedding Model: `gemini-embedding-001` (via `client.models.embed_content`)
- Generation Model: `gemini-2.5-flash` (via `client.models.generate_content`)
- Vector DB: `chromadb.PersistentClient(path="chroma_db/")`

## 2. Module Responsibilities
- `src/rag_app/config.py`: Load API key from `.env` (`os.getenv("GEMINI_API_KEY")`), define `PDF_DIR = "data/"`, `CHROMA_DIR = "chroma_db/"`, `COLLECTION_NAME = "pdf_docs"`, `EMBED_MODEL = "gemini-embedding-001"`, `GEN_MODEL = "gemini-2.5-flash"`.
- `src/rag_app/ingest.py`: Extract text per page from PDFs in `data/` using `pypdf`, split into chunks (`chunk_size=800`, `overlap=150`), generate embeddings using `gemini-embedding-001`, and upsert into ChromaDB with `page` and `source` metadata.
- `src/rag_app/retriever.py`: Embed user query with `gemini-embedding-001` and query ChromaDB for top-k (`k=4`) chunks with metadata.
- `src/rag_app/generator.py`: Send retrieved context + question to `gemini-2.5-flash` with strict grounding (answer ONLY from context; say "I don't know" if missing).
- `src/rag_app/main.py`: CLI entrypoint supporting `--ingest` and `--query "<question>"`.

## 3. Rules
- Strict Python type hints on all functions.
- Never use deprecated `google.generativeai`; strictly use `from google import genai`.
