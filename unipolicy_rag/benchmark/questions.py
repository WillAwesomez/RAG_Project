"""Load, save, and sanity-check the curated question benchmark."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from ..models import Passage, Question


def load_questions(path: Path) -> list[Question]:
    """Read a JSONL file of questions into :class:`Question` objects."""
    questions: list[Question] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(Question.model_validate_json(line))
    return questions


def save_questions(questions: list[Question], path: Path) -> None:
    """Write questions to ``path`` as JSONL."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for question in questions:
            f.write(question.model_dump_json() + "\n")


def validate_questions(questions: list[Question], passages: list[Passage]) -> list[str]:
    """Return a list of human-readable problems, empty if the set is valid.

    Checks: unique ids, non-empty text/reference, supporting passages exist,
    and ``evidence_sufficient`` is consistent with having supporting passages.
    """
    problems: list[str] = []
    passage_ids = {p.passage_id for p in passages}
    seen: set[str] = set()

    for q in questions:
        if q.question_id in seen:
            problems.append(f"{q.question_id}: duplicate question_id")
        seen.add(q.question_id)

        if not q.text.strip():
            problems.append(f"{q.question_id}: empty text")
        if not q.reference_answer.strip():
            problems.append(f"{q.question_id}: empty reference_answer")

        for pid in q.supporting_passage_ids:
            if pid not in passage_ids:
                problems.append(f"{q.question_id}: supporting passage {pid} not in passages")

        if not q.evidence_sufficient and q.supporting_passage_ids:
            problems.append(
                f"{q.question_id}: evidence_sufficient=False but supporting passages present"
            )

    return problems


def category_breakdown(questions: list[Question]) -> dict[str, int]:
    """Count questions per ``category`` (fact/exception/...)."""
    return dict(Counter(q.category for q in questions))
