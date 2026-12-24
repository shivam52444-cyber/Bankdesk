---
agent: 'builder'
description: Run lint, typecheck, pytest, and RAG sub-agent review
---
1. Run `uv run ruff check --fix src/ tests/`, `uv run pyright src/`, and `uv run pytest -q --tb=short`.
2. Invoke `reviewer` sub-agent to audit `src/rag_app/`.
3. Summarize test status and review findings in 3 bullets.
