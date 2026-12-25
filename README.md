# Production Regulatory RAG Pipeline: Iterative Evaluation & Optimization Case Study

An end-to-end Retrieval-Augmented Generation (RAG) system built on **RBI KYC Master Directions (`169MD.pdf`)**, benchmarked across **12 controlled experiments** on a **30-question stratified golden dataset** covering direct factual queries, multi-hop reasoning, unanswerable edge cases, dense tabular FPI rules, ambiguous queries, and Hinglish/Hindi code-mixed prompts.

---

## 1. Master Benchmark Matrix (All 12 Controlled Runs)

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

## 2. Iterative Engineering Log: Hypotheses, Diagnostics & Fixes

Instead of blindly tuning parameters, every architectural change was driven by diagnosing specific metric anomalies:

### Iteration 1: Solving the "High nDCG (`0.656`), Low Context Precision (`0.298`)" Paradox
* **Observation:** On the `k=5` baseline, `page_recall_at_k` was strong (`0.800`) and `nDCG@5` was solid (`0.656`), yet `context_precision_at_k` was stuck at `0.298`. Similarly, `exact_match` (`0.20`) and `explicit_groundedness` (`0.067`) looked artificially low despite accurate LLM answers.
* **Root-Cause Diagnosis:**
  1. **Ranking Inversion:** Relevant chunks were being retrieved in slots 3–5 rather than Rank 1–2, penalizing Average Precision.
  2. **Page-Level Denominator Bias:** In `eval_rag.py`, `reference_context_ids` included *all* chunks belonging to an expected PDF page (often 4–6 chunks per page), even when the answer resided in a single chunk. Retrieving that 1 exact answer chunk at Rank 1 yielded `1/4 = 0.25` precision—a false negative.
  3. **Lexical Rigidity:** Legal text paraphrased by Gemini failed strict string equality (`exact_match`), even when semantically 100% faithful.
* **Engineering Fix:**
  * Introduced a **Two-Stage Retrieval Pipeline** (`fetch_k=15..20` via FAISS Bi-Encoder $\rightarrow$ `top_k=4..5` via Cross-Encoder `ms-marco-MiniLM`).
  * Engineered a single-call batch-embedded **`SemanticContextPrecision`** and **`SemanticSimilarity`** judge (`cosine_similarity >= 0.72`) in `tests/eval_rag.py`.
* **Result:** `nDCG@5` jumped from **`0.6564` $\rightarrow$ `0.7140` (+5.8%)**, `Semantic Similarity` rose to **`0.8850`**, and true **`Semantic Context Precision`** was revealed at **`0.5837`** (nearly double the ID-based `0.3286`).

---

### Iteration 2: Retrieval Depth Diminishing Returns (`k = 3` vs `4` vs `5` vs `8` vs `10`)
* **Observation:** Increasing `k` from `3` $\rightarrow$ `4` $\rightarrow$ `5` $\rightarrow$ `8` improved `page_recall_at_k` from `0.733` $\rightarrow$ `0.767` $\rightarrow$ `0.800` $\rightarrow$ `0.833`. However, moving from **`k=8` to `k=10` yielded `0.000` recall gain (`0.8333` flat)** while dropping `page_precision_at_k` from `0.1125` to `0.0900`.
* **Decision:** Capped production `top_k` at **`4` or `5`**, avoiding unnecessary context bloat and latency while capturing ~89% semantic answer accuracy.

---

### Iteration 3: Fixed Character Splitting (800) vs. Recursive Semantic Chunking (550)
* **Hypothesis:** Fixed 800-character slicing cuts regulatory definitions and FPI tables mid-clause. Splitting recursively on structural boundaries (`\n\n` $\rightarrow$ `\n` $\rightarrow$ `. `) and merging adjacent units via cosine token similarity (`chunk_size=550`) should eliminate cross-clause noise.
* **Result & Trade-off:**
  * **Win:** Recursive Semantic Chunking + Reranker achieved the **highest `Semantic Context Precision` across all 12 runs (`0.6702`, a `+8.6%` jump over fixed chunks)** because every retrieved chunk contained a clean, self-contained rule.
  * **Trade-off:** Smaller 550-char chunks split multi-hop context across more fragments, slightly lowering `page_recall@5` (`0.733` vs `0.767`).

---

### Iteration 4: Testing Hybrid Search (`60% Dense FAISS + 40% Okapi BM25` via RRF)
* **Hypothesis:** Regulatory acronyms (`CKYCR`, `OVD`, `PML Rules, 2005`) and tabular categories (`FPI Category I/II/III`) might be missed by dense embeddings alone.
* **Result:** Weighted Reciprocal Rank Fusion (`rrf_k=60`) improved exact chunk ID precision (`0.3286` $\rightarrow$ `0.3540`) and `exact_match` (`0.200` $\rightarrow$ `0.233`), but produced **zero `page_recall@5` improvement (`0.7667`)** and identical `nDCG@5` (`0.7140`).
* **Architectural Lesson:** The remaining ~20% recall gap was not caused by English keyword misses—it was caused by **code-mixed Hinglish queries** (e.g., *"Bank certified copy kaise leta hai?"*) failing cross-lingual matching against English legal text and an English-only Cross-Encoder.

---

### Iteration 5: Selective Hinglish Query Normalization (`retrieve_rewritten_reranked`)
* **Engineering Fix:** Added a zero-overhead heuristic detector (`_needs_query_rewrite`) that checks for Devanagari script or Hinglish markers. Clean English queries bypass the rewriter completely (**0 extra API calls / 0 latency**), while Hinglish/Hindi queries are translated into formal RBI regulatory English before FAISS retrieval and Cross-Encoder reranking (while preserving the original user query for final answer synthesis).
* **Result:** Achieved the **highest `Semantic Similarity` (`0.9091` — ~91% answer accuracy)** across the entire benchmark suite (`+2.4%` over standard reranking and `+4.0%` over baseline).

---

## 3. Recommended Production Configuration

Based on empirical accuracy, latency, and token economics:
* **Chunking:** Recursive boundary-aware chunks (`650–750` chars) to balance self-contained rule precision with multi-hop table completeness.
* **Retrieval:** Selective Hinglish-to-English Query Rewriter $\rightarrow$ Dense FAISS (`fetch_k=20`) $\rightarrow$ Cross-Encoder Reranker (`top_k=5`).
* **Evaluation:** Track `Semantic Similarity` and `Semantic Context Precision` alongside `nDCG@k` rather than relying solely on brittle exact-string or page-wide ID metrics.
