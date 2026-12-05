"""Split Documents into a *shared* set of Passages.

Both retrievers index the exact same ``list[Passage]``, which is what makes
the BM25-vs-dense comparison controlled.
"""
from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ..config import Settings
from ..models import Passage


def chunk_documents(docs: list[Document], chunk_size: int, overlap: int) -> list[Document]:
    """Split each Document into smaller overlapping Document chunks.

    Implementation: ``RecursiveCharacterTextSplitter(chunk_size=chunk_size,
    chunk_overlap=overlap).split_documents(docs)``.

    See: https://reference.langchain.com/python/langchain-text-splitters/character/RecursiveCharacterTextSplitter
    """
    raise NotImplementedError("TODO: run RecursiveCharacterTextSplitter")


def build_passages(docs: list[Document], settings: Settings) -> list[Passage]:
    """Turn chunked Documents into :class:`Passage` objects with stable ids.

    Implementation:
      - ``chunk_documents(docs, settings.chunk_size, settings.chunk_overlap)``.
      - For each chunk, build a :class:`Passage` carrying the text and metadata
        (doc_id, source_url, captured_date, academic_year) pulled from the
        chunk's ``metadata``.
      - Assign ``passage_id`` like ``f"{doc_id}:{i:04d}"``. If ``char_start``/
        ``char_end`` are unavailable from the splitter, leave them 0 or compute
        by ``doc.page_content.find(text)``.
    """
    raise NotImplementedError("TODO: chunk then map to Passage models")


def save_passages(passages: list[Passage], path: Path) -> None:
    """Write passages to ``path`` as JSONL (one JSON object per line).

    Implementation: ``path.parent.mkdir(parents=True, exist_ok=True)``, then for
    each passage write ``passage.model_dump_json() + "\\n"``.
    """
    raise NotImplementedError("TODO: write JSONL")


def load_passages(path: Path) -> list[Passage]:
    """Read a JSONL file of passages back into :class:`Passage` objects.

    Implementation: for each non-empty line, ``Passage.model_validate_json(line)``.
    """
    raise NotImplementedError("TODO: read JSONL")
