# Production Regulatory RAG Pipeline: Iterative Evaluation & Optimization Case Study

An end-to-end Retrieval-Augmented Generation (RAG) system built on **RBI KYC Master Directions (`169MD.pdf`)**, benchmarked across **12 controlled experiments** on a **30-question stratified golden dataset** covering direct factual queries, multi-hop reasoning, unanswerable edge cases, dense tabular FPI rules, ambiguous queries, and Hinglish/Hindi code-mixed prompts.

---

## 1. Project Architecture & Repository Layout

```text
├── data/                           # Source regulatory PDFs (169MD.pdf)
|__.vscode/                         setting.json
|____AGENTS.md
|____.github/agents                #(builder.agent.md,architect.agent.md,reviewer.aent.md)
|_____.github/hooks               #(hooks)
|______.github/prompts              #reusablepropts
|_______.kilo/                     #Kilo code setup
|_____________                     #env file                      
├── vector_store/                 # Persisted FAISS index & fixed-chunk metadata
├── result/                       # Saved JSON benchmark reports across k & retrieval modes
├── src/rag_app/
│   ├── config.py                 # Model names, paths, and environment loading
│   ├── ingest.py                 # Fixed-overlap & Recursive Semantic PDF chunking + FAISS indexing
│   ├── retriever.py              # Bi-Encoder FAISS, Okapi BM25 + RRF Hybrid, Cross-Encoder & Hinglish Rewriter
│   ├── reranker.py               # Lazy-loaded Cross-Encoder reranking (ms-marco-MiniLM)
│   ├── generator.py              # Grounded answer synthesis with strict refusal guardrails
│   └── main.py                   # CLI entrypoint for ingestion and side-by-side querying
└── tests/
    ├── golden_dataset.json       # 30 stratified evaluation cases across 6 categories
    ├── eval_rag.py               # Evaluation harness (Semantic Similarity, Semantic Context Precision, nDCG@k, Recall
    └── test_rag.py               # Unit & regression test suite (pytest)
```

---

## 2. Quickstart & How to Run

### Prerequisites
* Python 3.12+
* [`uv`](https://astral.sh) (recommended) or `pip`
* A Google Gemini API key

### Step 1: Clone & Install Dependencies
```bash
git clone <your-repo-url>
cd <your-repo-folder>
uv sync
```

### Step 2: Configure Environment Variables
Create a `.env` file in the project root:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### Step 3: Ingest PDFs & Build the FAISS Vector Store
Place your regulatory PDF inside `data/` and run ingestion:
```bash
# Windows (PowerShell / CMD)
set "PYTHONPATH=src" && uv run python -m rag_app.main --ingest

# Linux / macOS
PYTHONPATH=src uv run python -m rag_app.main --ingest
```

To build a separate vector store using **Recursive Semantic Chunking**:
```bash
set "PYTHONPATH=src" && uv run python -c "from rag_app.ingest import ingest; ingest(vector_dir='vector_store_semantic', strategy='semantic')"
```

### Step 4: Run Interactive Queries (Baseline vs. Reranked)
```bash
set "PYTHONPATH=src" && uv run python -m rag_app.main --query "What are the customer due diligence requirements for Category III FPIs?"
```

### Step 5: Run Unit Tests & Linting
```bash
uv run pytest
uv run ruff check .
```

### Step 6: Run the Evaluation Harness (`eval_rag.py`)
```bash
# 1. Fast Dry-Run (0 API calls — validates dataset & metric math)
set "PYTHONPATH=src" && uv run python tests/eval_rag.py --k 5

# 2. Live Comparison (Baseline Bi-Encoder vs. Cross-Encoder Reranked)
set "PYTHONPATH=src" && uv run python tests/eval_rag.py --execute-rag --mode compare --k 5 --output result/rag_compare_k5.json

# 3. Live Hybrid Search (60% FAISS + 40% BM25 RRF + Cross-Encoder)
set "PYTHONPATH=src" && uv run python tests/eval_rag.py --execute-rag --mode hybrid --k 5 --output result/rag_hybrid_k5.json

# 4. Live Hinglish Query Rewriter + Cross-Encoder Reranked
set "PYTHONPATH=src" && uv run python tests/eval_rag.py --execute-rag --mode rewritten --k 5 --output result/rag_rewritten_k5.json
```

---

## 3. Master Benchmark Matrix (All 12 Controlled Runs)

> **Setup Invariants:** Same LLM generator (`gemini-3.5-flash-lite`), same embedding model, and the exact same 30-case golden dataset across all runs to isolate retrieval and chunking impact without model-drift bias.

### A. Retrieval Depth Scaling (`k = 3, 4, 5, 8, 10`) — Fixed 800-Char Chunking

| Architecture | `k` | `Semantic Similarity` | `Semantic Context Precision` | `Context Precision@k` (ID) | `Page Recall@k` | `Page Precision@k` | `nDCG@k` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bi-Encoder Baseline** | 3 | — | — | `0.2538` | `0.7333` | **`0.2556`** | `0.6230` |
| **Bi-Encoder Baseline** | 4 | `0.8624` | — | `0.2878` | `0.7667` | `0.2000` | `0.6397` |
| **Bi-Encoder + Cross-Encoder** | **4** | **`0.8860`** | — | `0.3286` | `0.7667` | `0.2000` | **`0.7140`** |
| **Bi-Encoder Baseline** | 5 | `0.8687` | `0.5469` | `0.2980` | **`0.8000`** | `0.1733` | `0.6564` |
| **Bi-Encoder + Cross-Encoder** | **5** | `0.8850` | `0.5837` | `0.3286` | `0.7667` | `0.1600` | **`0.7140`** |
| **Bi-Encoder Baseline** | 8 | `0.8919` | — | `0.3213` | **`0.8333`** | `0.1125` | `0.6683` |
| **Bi-Encoder Baseline** | 10 | `0.8977` | — | `0.3248` | **`0.8333`** | `0.0900` | `0.6683` |
| **Bi-Encoder + Cross-Encoder** | 10 | **`0.8998`** | — | **`0.3570`** | **`0.8333`** | `0.0900` | **`0.7414`** |

### B. Architecture & Chunking Showdown (`k = 5` Sweet Spot)

| Pipeline Variant | Chunking Strategy | `Semantic Similarity` | `Semantic Context Precision` | `Context Precision@5` (ID) | `Page Recall@5` | `nDCG@5` | Key Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. Bi-Encoder Baseline** | Fixed (800) | `0.8687` | `0.5469` | `0.2980` | **`0.8000`** | `0.6564` | Fast baseline, but relevant chunks sit lower in rank. |
| **2. Bi-Encoder + Cross-Encoder** | Fixed (800) | `0.8850` | `0.5837` | `0.3286` | `0.7667` | **`0.7140`** | **+5.8% nDCG@5** jump; lifts true context to Rank 1–2. |
| **3. Hybrid (FAISS + BM25) + Reranker** | Fixed (800) | `0.8877` | `0.5846` | **`0.3540`** | `0.7667` | **`0.7140`** | Boosts exact chunk ID precision (+2.5%), 0 recall gain. |
| **4. Recursive Semantic + Baseline** | Semantic (550) | `0.8670` | `0.5844` | `0.1692` | `0.7000` | `0.5501` | Smaller chunks isolate rules cleanly, lower multi-hop recall. |
| **5. Recursive Semantic + Reranker** | Semantic (550) | `0.8819` | **`0.6702`** 🏆 | `0.2205` | `0.7333` | `0.6370` | **Highest Semantic Precision (+8.6% over fixed chunks)**. |
| **6. Hinglish Rewriter + Reranker** | Fixed (800) | **`0.9091`** 🏆 | `0.5758` | `0.3305` | `0.7667` | `0.7102` | **Highest Answer Accuracy (~91%)** via query normalization. |

---

## 4. Iterative Engineering Log: Hypotheses, Diagnostics & Fixes

### Iteration 1: Solving the "High nDCG (`0.656`), Low Context Precision (`0.298`)" Paradox
* **Observation:** On the `k=5` baseline, `page_recall_at_k` was strong (`0.800`) and `nDCG@5` was solid (`0.656`), yet `context_precision_at_k` was stuck at `0.298`. Similarly, `exact_match` (`0.20`) and `explicit_groundedness` (`0.067`) looked artificially low despite accurate LLM answers.
* **Root-Cause Diagnosis:**
  1. **Ranking Inversion:** Relevant chunks were retrieved in slots 3–5 rather than Rank 1–2, penalizing Average Precision.
  2. **Page-Level Denominator Bias:** `reference_context_ids` included *all* chunks belonging to an expected PDF page (often 4–6 chunks per page), even when the answer resided in a single chunk. Retrieving that 1 exact answer chunk at Rank 1 scored `1/4 = 0.25`—a false negative.
  3. **Lexical Rigidity:** Legal text paraphrased by the LLM failed strict string equality (`exact_match`), even when semantically faithful.
* **Engineering Fix:** Introduced a **Two-Stage Retrieval Pipeline** (`fetch_k=15..20` via FAISS $\rightarrow$ `top_k=4..5` via Cross-Encoder `ms-marco-MiniLM`) and built a single-call batch-embedded **`SemanticContextPrecision`** and **`SemanticSimilarity`** judge (`cosine_similarity >= 0.72`).
* **Result:** `nDCG@5` jumped from **`0.6564` $\rightarrow$ `0.7140` (+5.8%)**, `Semantic Similarity` rose to **`0.8850`**, and true **`Semantic Context Precision`** was revealed at **`0.5837`**.

### Iteration 2: Retrieval Depth Diminishing Returns (`k = 3` vs `4` vs `5` vs `8` vs `10`)
* **Observation:** Increasing `k` from `3` $\rightarrow$ `8` improved `page_recall_at_k` (`0.733` $\rightarrow$ `0.833`), but moving from **`k=8` to `k=10` yielded `0.000` recall gain (`0.8333` flat)** while dropping `page_precision_at_k` to `0.0900`.
* **Decision:** Capped production `top_k` at **`4` or `5`**, avoiding unnecessary context bloat and latency.

### Iteration 3: Fixed Character Splitting (800) vs. Recursive Semantic Chunking (550)
* **Result & Trade-off:** Recursive boundary splitting (`\n\n` $\rightarrow$ `\n` $\rightarrow$ `. `) merged via cosine token similarity achieved the **highest `Semantic Context Precision` across all 12 runs (`0.6702`, `+8.6%` over fixed chunks)**, though smaller 550-char chunks slightly lowered `page_recall@5` (`0.733` vs `0.767`) on multi-hop queries.

### Iteration 4: Testing Hybrid Search (`60% Dense FAISS + 40% Okapi BM25` via RRF)
* **Result:** Weighted Reciprocal Rank Fusion (`rrf_k=60`) improved exact chunk ID precision (`0.3286` $\rightarrow$ `0.3540`), but produced **zero `page_recall@5` improvement (`0.7667`)** because remaining misses were code-mixed Hinglish queries rather than missing English keywords.

### Iteration 5: Selective Hinglish Query Normalization (`retrieve_rewritten_reranked`)
* **Engineering Fix:** Added a zero-overhead heuristic detector (`_needs_query_rewrite`) so clean English queries incur **0 extra API calls**, while Hinglish/Hindi queries are translated into formal RBI regulatory English before retrieval and Cross-Encoder reranking.


> **TL;DR / Recommended Default**
> - **English / Precision queries:** Use **Hybrid (FAISS + BM25) + Cross-Encoder Reranker** (fixed 800-char chunks) for the best balance of recall (`0.7667`) and chunk ID precision (`0.3540`).
> - **Hinglish / Code-mixed queries:** Enable the **Hinglish Rewriter + Reranker** (`--mode rewritten`) to reach the highest overall answer accuracy (`0.9091` semantic similarity).
> - **Retrieval depth:** Cap **`k` at 4–5** (`k=8→10` yields zero recall gain while increasing context bloat and latency).