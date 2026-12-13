"""Tests for retrieval.dense.

Skipped unless ``sentence-transformers`` is installed (heavy dependency).
"""
from __future__ import annotations

import pytest

from unipolicy_rag.models import Passage
from unipolicy_rag.retrieval.dense import DenseRetriever

pytest.importorskip("sentence_transformers")


def _passage(pid: str, text: str) -> Passage:
    return Passage(
        passage_id=pid, doc_id="d1", text=text,
        char_start=0, char_end=len(text),
        source_url="http://x", captured_date="2026-01-01",
    )


def test_dense_returns_top_k() -> None:
    passages = [
        _passage("p1", "the deadline to withdraw is in week ten"),
        _passage("p2", "tuition refunds are processed after the semester"),
        _passage("p3", "academic standing requires a minimum GPA"),
    ]
    retriever = DenseRetriever()
    retriever.index(passages)
    results = retriever.retrieve("when can I withdraw from a course", k=2)
    assert len(results) == 2
    assert results[0].score >= results[1].score


def test_dense_embedding_shape() -> None:
    retriever = DenseRetriever()
    arr = retriever._embed(["a", "b", "c"])
    assert arr.shape[0] == 3
