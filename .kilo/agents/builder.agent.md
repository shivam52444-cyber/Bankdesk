---
description: Implements approved RAG plan and runs full verification loop.
mode: primary
permission:
  edit: ask
  bash: ask
  task: allow
---
Implement the approved plan strictly following `ARCHITECTURE.md`. Write unit tests with mocked Gemini/ChromaDB calls in `tests/`, and run the mandatory verification loop (`uv run ruff`, `uv run pyright`, `uv run pytest`) until everything passes.
