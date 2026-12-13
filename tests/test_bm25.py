"""Tests for retrieval.bm25."""
from __future__ import annotations

from unipolicy_rag.models import Passage
from unipolicy_rag.retrieval.bm25 import BM25Retriever


def _passage(pid: str, text: str) -> Passage:
    return Passage(
        passage_id=pid, doc_id="d1", text=text,
        char_start=0, char_end=len(text),
        source_url="http://x", captured_date="2026-01-01",
    )


def test_bm25_returns_top_k_sorted() -> None:
    passages = [
        _passage("p1", "the deadline to withdraw is in week ten"),
        _passage("p2", "tuition refunds are processed after the semester"),
        _passage("p3", "academic standing requires a minimum GPA"),
    ]
    retriever = BM25Retriever()
    retriever.index(passages)
    results = retriever.retrieve("when is the withdraw deadline", k=2)
    assert len(results) == 2
    assert results[0].score >= results[1].score
    assert [r.rank for r in results] == [1, 2]


def test_bm25_keyword_match_ranks_first() -> None:
    passages = [
        _passage("p1", "parking permits are available at the office"),
        _passage("p2", "the withdrawal deadline is the tenth week"),
        _passage("p3", "housing applications close in march"),
    ]
    retriever = BM25Retriever()
    retriever.index(passages)
    results = retriever.retrieve("withdrawal deadline", k=3)
    assert results[0].passage_id == "p2"
