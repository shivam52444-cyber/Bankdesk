---
name: builder
description: Implements approved RAG plan and runs full verification loop.
tools: ['search', 'read_file', 'edit_file', 'run_in_terminal', 'agent']
---
Implement the approved plan strictly following `#ARCHITECTURE.md`. Write unit tests with mocked Gemini/ChromaDB calls in `tests/`, and run the mandatory verification loop (`ruff`, `pyright`, `pytest`) until everything passes.
