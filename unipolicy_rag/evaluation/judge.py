"""Human-review harness (the primary evaluation method).

Turns generated answers into a review spreadsheet and a tiny interactive CLI so
the two researchers can score correctness / citation support / error type.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..models import Answer, Question


def build_review_table(answers: list[Answer], questions: list[Question]) -> pd.DataFrame:
    """Flatten answers + questions into one row per (question, config) for review.

    Columns to include: question_id, config, category, reference_answer,
    generated_answer, abstained, citations, evidence_sufficient, plus empty
    scoring columns ``correct``, ``citation_supported``, ``error_type``, ``note``.
    """
    raise NotImplementedError("TODO: join answers to questions and add blank score columns")


def interactive_review(df: pd.DataFrame) -> pd.DataFrame:
    """Prompt the reviewer row-by-row and fill in the scoring columns.

    Implementation: loop over rows, print the question/reference/generated
    answer, ``input()`` for correct (y/n), citation_supported (y/n), and
    error_type (blank for none). Return the updated DataFrame.
    """
    raise NotImplementedError("TODO: CLI loop that mutates and returns df")


def save_reviews(df: pd.DataFrame, path: Path) -> None:
    """Write the review table to CSV."""
    raise NotImplementedError("TODO: df.to_csv(path, index=False)")


def main() -> None:
    """CLI entry point: load answers + questions, review, save.

    Run via ``python -m unipolicy_rag.evaluation.judge``.
    """
    raise NotImplementedError("TODO: wire load -> review -> save with argparse paths")
