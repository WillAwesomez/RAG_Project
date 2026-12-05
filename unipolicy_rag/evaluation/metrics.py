"""Core evaluation metrics for the three configurations.

Recall@k is computed automatically from retrieved passages. Correctness and
citation support are decided by human review (or an LLM judge) and recorded
separately; the functions here provide the scoring rules and aggregation.
"""
from __future__ import annotations

from ..models import Answer, Question, RetrievedPassage


def recall_at_k(question: Question, retrieved: list[RetrievedPassage], k: int) -> float:
    """Return 1.0 if any gold supporting passage is in the top-``k``, else 0.0.

    Implementation: intersect ``question.supporting_passage_ids`` with the first
    ``k`` retrieved ids; return ``1.0`` if non-empty, else ``0.0``.
    """
    raise NotImplementedError("TODO: check overlap of gold ids with top-k")


def mean_recall(results: list[tuple[Question, list[RetrievedPassage]]], k: int) -> float:
    """Average :func:`recall_at_k` across all (question, retrieved) pairs.

    Implementation: ``sum(...) / len(results)`` (guard against empty list).
    """
    raise NotImplementedError("TODO: average recall over results")


def citation_supported(answer: Answer, passages: list[RetrievedPassage]) -> bool | None:
    """Whether the answer's claims are backed by its cited passages.

    NOTE: This is a *human-review* decision in our study (the proposal's primary
    method). This function is a placeholder that returns ``None`` (needs human
    judgment). You may later implement a naive heuristic (every citation exists
    and non-empty when not abstained), but treat its output as weak evidence.
    """
    raise NotImplementedError("TODO: (optional) heuristic; return None for human review")


def abstention_correct(question: Question, answer: Answer) -> bool | None:
    """True if the system abstained exactly when evidence was insufficient.

    Implementation: if ``question.evidence_sufficient`` is True, correct means
    ``not answer.abstained``; if False, correct means ``answer.abstained``.
    """
    raise NotImplementedError("TODO: compare abstained vs evidence_sufficient")
