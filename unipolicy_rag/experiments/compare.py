"""Aggregate results into the per-config comparison table (answers RQ1–RQ3).

Entry point: ``python -m unipolicy_rag.experiments.compare``.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..models import Answer, EvalResult


def summarize(answers: list[Answer], evals: list[EvalResult]) -> pd.DataFrame:
    """Produce one row per config with headline metrics.

    Columns: config, n_answers, correctness_rate, citation_support_rate,
    abstention_accuracy, recall@k (per k). Use ``evals`` for correctness /
    citation / abstention and any stored recall; join on (question_id, config).
    """
    raise NotImplementedError("TODO: aggregate per-config metrics into a table")


def print_comparison(summary: pd.DataFrame) -> None:
    """Print the comparison table to the console."""
    raise NotImplementedError("TODO: print(summary.to_string())")


def main() -> None:
    """CLI: load answers + evals, summarize, print.

    Run via ``python -m unipolicy_rag.experiments.compare``.
    """
    raise NotImplementedError("TODO: wire load -> summarize -> print")
