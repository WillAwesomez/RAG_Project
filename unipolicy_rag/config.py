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
    retrieval_dir: Path = Path("data/outputs/retrieval")
    eval_dir: Path = Path("data/outputs/eval")

    # --- Ingestion / chunking ---------------------------------------------
    chunk_size: int = 1200         # target chars per passage (≈300-400 tokens)
    chunk_overlap: int = 100       # chars shared between adjacent passages

    # --- Retrieval ---------------------------------------------------------
    top_k: int = 5                 # passages fed to the generator (both RAG configs)
    embedding_model: str = "all-MiniLM-L6-v2"  # see retrieval/dense.py

    # --- Generation (shared decoding settings) -----------------------------
    llm_temperature: float = 0.0   # 0 = deterministic, keeps comparison controlled
    llm_max_tokens: int = 512

    # --- LLM provider -------------------------------------------------------
    llm_provider: str = "deepseek"  # "deepseek" | "mock"
    deepseek_model: str = "deepseek-flash"  # "deepseek-flash" | "deepseek-v4-pro"
    deepseek_base_url: str = "https://api.deepseek.com"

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
    """
    return Settings()


def load_settings(path: str | Path | None = None) -> Settings:
    """Load settings from a JSON file, or return defaults when ``path`` is None.
    """
    if not path:
        return default_settings()
    if isinstance(path, str):
        path = Path(path)

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
        return Settings(**data)
        
    


def save_settings(settings: Settings, path: str | Path) -> None:
    """Persist ``settings`` to a JSON file (used to record each run's config).
    """
    if isinstance(path, str):
        path = Path(path)
    path.write_text(json.dumps(settings.model_dump(mode="json"), indent=2))
