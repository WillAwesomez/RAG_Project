"""Tests for evaluation.metrics (Stage 2)."""
from __future__ import annotations

import pytest


def test_recall_at_k_hit_and_miss() -> None:
    """recall_at_k is 1.0 on hit, 0.0 on miss, and respects k."""
    pytest.skip("implement in Stage 2")


def test_abstention_correctness() -> None:
    """abstention_correct matches abstained to evidence_sufficient."""
    pytest.skip("implement in Stage 2")
