# RAG Project Agent Rules

## 1. Safety & Token Rules
- Always use `uv run` for Python commands and tests.
- NEVER read raw `.pdf` files in `data/` or binary files in `chroma_db/` directly. Use a short `pypdf` Python snippet to check page count and first 300 chars only.
- NEVER read, print, or modify `.env`.
- Strictly follow `ARCHITECTURE.md`.

## 2. Verification Loop (Mandatory)
After every code edit, you MUST run:
1. `uv run ruff format src/ tests/`
2. `uv run ruff check src/ tests/`
3. `uv run pyright src/`
4. `uv run pytest -q --tb=short`
Fix all errors until exit code 0. Stop and ask after 3 failed attempts.
