"""Tests for ingestion.chunker (Stage 2)."""
from __future__ import annotations

import pytest

from langchain_core.documents import Document

from unipolicy_rag.ingestion import chunker


def test_chunk_documents_respects_size() -> None:
    """Chunks should not exceed the target size and should carry metadata."""
    pytest.skip("implement in Stage 2")


def test_build_passages_assigns_unique_ids() -> None:
    """Every Passage must have a unique passage_id and its doc metadata."""
    pytest.skip("implement in Stage 2")


def test_passages_roundtrip_jsonl(tmp_path) -> None:
    """save_passages -> load_passages should be lossless."""
    pytest.skip("implement in Stage 2")
