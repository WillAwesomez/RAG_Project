"""Tests for ingestion.chunker."""
from __future__ import annotations

from langchain_core.documents import Document

from unipolicy_rag.config import Settings
from unipolicy_rag.ingestion import chunker


def _make_doc(doc_id: str, text: str) -> Document:
    return Document(
        page_content=text,
        metadata={"doc_id": doc_id, "source_url": "http://x", "captured_date": "2026-01-01"},
    )


def test_chunk_documents_respects_size() -> None:
    text = "word " * 1000  # ~5000 chars
    chunks = chunker.chunk_documents([_make_doc("d1", text)], chunk_size=500, overlap=50)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.page_content) <= 500 + 50


def test_build_passages_assigns_unique_ids() -> None:
    docs = [_make_doc("d1", "alpha beta gamma delta " * 50)]
    passages = chunker.build_passages(docs, Settings(chunk_size=200, chunk_overlap=20))
    ids = [p.passage_id for p in passages]
    assert len(ids) == len(set(ids))
    assert all(p.doc_id == "d1" for p in passages)


def test_passages_roundtrip_jsonl(tmp_path) -> None:
    docs = [_make_doc("d1", "hello world " * 20)]
    passages = chunker.build_passages(docs, Settings(chunk_size=100, chunk_overlap=10))
    path = tmp_path / "passages.jsonl"
    chunker.save_passages(passages, path)
    loaded = chunker.load_passages(path)
    assert [p.model_dump() for p in loaded] == [p.model_dump() for p in passages]
