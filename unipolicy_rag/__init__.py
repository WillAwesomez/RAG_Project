"""University Policy RAG — research prototype.

Compares three answer configurations over a curated policy-question benchmark:
  1. standalone  — LLM with no retrieval
  2. bm25        — LLM + BM25 keyword retrieval
  3. dense       — LLM + dense (semantic) retrieval

See `plan.md` at the repo root for the full design.
"""

__version__ = "0.1.0"
