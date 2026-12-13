"""Core evaluation metrics for the three configurations.

Recall@k is computed automatically from retrieved passages. Correctness is a
human-review decision; citation support and abstention get heuristic defaults
here but remain weak evidence (the proposal's primary method is human review).
"""
from __future__ import annotations

from ..models import Answer, Question, RetrievedPassage


def recall_at_k(question: Question, retrieved: list[RetrievedPassage], k: int) -> float:
    """Return 1.0 if any gold supporting passage is in the top-``k``, else 0.0."""
    if not question.supporting_passage_ids:
        return 0.0
    gold = set(question.supporting_passage_ids)
    top = {r.passage_id for r in retrieved[:k]}
    return 1.0 if gold & top else 0.0


def mean_recall(results: list[tuple[Question, list[RetrievedPassage]]], k: int) -> float:
    """Average :func:`recall_at_k` across all (question, retrieved) pairs."""
    if not results:
        return 0.0
    return sum(recall_at_k(q, r, k) for q, r in results) / len(results)


def citation_supported(answer: Answer, passages: list[RetrievedPassage]) -> bool:
    """Weak heuristic for citation support (not a substitute for human review).

    Returns True if the answer abstains (no claims to support) or every cited id
    is among the retrieved passages. A non-abstained answer with zero citations
    is treated as unsupported.
    """
    if answer.abstained:
        return True
    if not answer.citations:
        return False
    retrieved_ids = {p.passage_id for p in passages}
    return all(c in retrieved_ids for c in answer.citations)


def abstention_correct(question: Question, answer: Answer) -> bool:
    """True if the system abstained exactly when evidence was insufficient."""
    if question.evidence_sufficient:
        return not answer.abstained
    return answer.abstained
