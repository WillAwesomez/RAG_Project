"""Central configuration for the RAG pipeline.

Everything tunable lives here so the three configurations (standalone /
bm25 / dense) run under identical, controlled settings: same model, same
prompt temperature, same top-k, same passages.
"""
from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel


class Settings(BaseModel):
    """Typed settings for the whole experiment.

    Every field has a default so the project runs out of the box. Override
    them by passing a JSON dict to :func:`load_settings`.
    """

    # --- Paths -------------------------------------------------------------
    data_dir: Path = Path("data")
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    benchmark_dir: Path = Path("data/benchmark")
    outputs_dir: Path = Path("data/outputs")
    manifest_path: Path = Path("data/manifest.csv")
    passages_path: Path = Path("data/processed/passages.jsonl")
    questions_path: Path = Path("data/benchmark/questions.jsonl")
    predictions_dir: Path = Path("data/outputs/predictions")
    eval_dir: Path = Path("data/outputs/eval")

    # --- Ingestion / chunking ---------------------------------------------
    chunk_size: int = 400          # target tokens per passage
    chunk_overlap: int = 50        # tokens shared between adjacent passages

    # --- Retrieval ---------------------------------------------------------
    top_k: int = 5                 # passages fed to the generator (both RAG configs)
    embedding_model: str = "all-MiniLM-L6-v2"  # see retrieval/dense.py

    # --- Generation (shared decoding settings) -----------------------------
    llm_temperature: float = 0.0   # 0 = deterministic, keeps comparison controlled
    llm_max_tokens: int = 512

    # --- Evaluation --------------------------------------------------------
    recall_ks: list[int] = [1, 5]  # k values for Recall@k
    ragas_metrics: list[str] = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ]


def default_settings() -> Settings:
    """Return a fresh :class:`Settings` with all default values.

    Implementation: simply ``return Settings()``.
    """
    raise NotImplementedError("TODO: return Settings()")


def load_settings(path: str | Path | None = None) -> Settings:
    """Load settings from a JSON file, or return defaults when ``path`` is None.

    Implementation:
      - If ``path`` is None, call :func:`default_settings`.
      - Else read the file, ``json.load`` it, and ``return Settings(**data)``.
      - (Optional) also merge env vars later, e.g. for the LLM API key.
    """
    raise NotImplementedError("TODO: read JSON and construct Settings")


def save_settings(settings: Settings, path: str | Path) -> None:
    """Persist ``settings`` to a JSON file (used to record each run's config).

    Implementation: ``path.write_text(json.dumps(settings.model_dump(), indent=2))``.
    """
    raise NotImplementedError("TODO: write settings as JSON")
