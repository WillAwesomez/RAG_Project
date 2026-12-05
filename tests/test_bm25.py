"""Tests for retrieval.bm25 (Stage 2)."""
from __future__ import annotations

import pytest


def test_bm25_returns_top_k_sorted() -> None:
    """Results should be sorted best-first and length <= k."""
    pytest.skip("implement in Stage 2")


def test_bm25_keyword_match_ranks_first() -> None:
    """A passage containing exact query keywords should rank above others."""
    pytest.skip("implement in Stage 2")
