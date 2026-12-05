"""Load, save, and sanity-check the curated question benchmark."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from ..models import Passage, Question


def load_questions(path: Path) -> list[Question]:
    """Read a JSONL file of questions into :class:`Question` objects.

    Implementation: mirror ``chunker.load_passages`` but with
    ``Question.model_validate_json(line)``.
    """
    raise NotImplementedError("TODO: read JSONL of questions")


def save_questions(questions: list[Question], path: Path) -> None:
    """Write questions to ``path`` as JSONL."""
    raise NotImplementedError("TODO: write JSONL of questions")


def validate_questions(questions: list[Question], passages: list[Passage]) -> list[str]:
    """Return a list of human-readable problems, empty if the set is valid.

    Checks to implement:
      - Every ``supporting_passage_ids`` entry exists in ``passages``.
      - Question ids are unique.
      - Every question has a non-empty ``reference_answer`` and ``text``.
      - ``evidence_sufficient`` is consistent with ``supporting_passage_ids``
        (an "insufficient" question should have no gold supporting passages).
    """
    raise NotImplementedError("TODO: run validation checks, return problem strings")


def category_breakdown(questions: list[Question]) -> dict[str, int]:
    """Count questions per ``category`` (fact/exception/...)."""
    raise NotImplementedError("TODO: Counter(q.category for q in questions)")
