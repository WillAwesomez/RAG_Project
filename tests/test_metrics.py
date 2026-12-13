"""Tests for evaluation.metrics."""
from __future__ import annotations

from unipolicy_rag.evaluation import metrics
from unipolicy_rag.models import Answer, Question, RetrievedPassage


def _question(sufficient: bool, gold: list[str]) -> Question:
    return Question(
        question_id="q1", text="q", category="fact",
        reference_answer="a", evidence_sufficient=sufficient,
        supporting_passage_ids=gold,
    )


def _retrieved(ids: list[str]) -> list[RetrievedPassage]:
    return [
        RetrievedPassage(passage_id=pid, score=1.0, rank=i, text="t")
        for i, pid in enumerate(ids, start=1)
    ]


def test_recall_at_k_hit_and_miss() -> None:
    q = _question(True, ["p3"])
    assert metrics.recall_at_k(q, _retrieved(["p1", "p2", "p3"]), k=3) == 1.0
    assert metrics.recall_at_k(q, _retrieved(["p1", "p2"]), k=2) == 0.0
    # k slices the retrieved list
    assert metrics.recall_at_k(q, _retrieved(["p3", "p1"]), k=1) == 1.0


def test_abstention_correctness() -> None:
    sufficient = _question(True, ["p1"])
    insufficient = _question(False, [])

    answered = Answer(question_id="q1", config="bm25", text="a", abstained=False)
    abstained = Answer(question_id="q1", config="bm25", text="idk", abstained=True)

    assert metrics.abstention_correct(sufficient, answered) is True
    assert metrics.abstention_correct(sufficient, abstained) is False
    assert metrics.abstention_correct(insufficient, abstained) is True
    assert metrics.abstention_correct(insufficient, answered) is False


def test_mean_recall_empty() -> None:
    assert metrics.mean_recall([], k=5) == 0.0
