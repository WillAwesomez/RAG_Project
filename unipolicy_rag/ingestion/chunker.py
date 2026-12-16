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

    Note: ``RecursiveCharacterTextSplitter`` sizes chunks in *characters*, not
    tokens. That is the intended simplification for this prototype (token-accurate
    splitting would add a tokenizer dependency without changing the comparison).
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    return splitter.split_documents(docs)


def build_passages(docs: list[Document], settings: Settings) -> list[Passage]:
    """Turn chunked Documents into :class:`Passage` objects with stable ids.

    ``char_start``/``char_end`` are located by searching each chunk's text in its
    parent document; this is approximate for overlapping repeated text but is
    unused downstream and only kept as provenance metadata.
    """
    chunks = chunk_documents(docs, settings.chunk_size, settings.chunk_overlap)

    # Original full text per doc_id, for offset lookup.
    full_text: dict[str, str] = {}
    for doc in docs:
        doc_id = doc.metadata.get("doc_id", "unknown")
        full_text.setdefault(doc_id, doc.page_content)

    counters: dict[str, int] = {}
    passages: list[Passage] = []
    for chunk in chunks:
        doc_id = chunk.metadata.get("doc_id", "unknown")
        title = chunk.metadata.get("title")
        text = chunk.page_content
        # Prepend the page title so the semester/year (e.g. "Fall 2023") stays
        # retrievable — extract_main_text strips it from the body. Without this,
        # the archived drop/withdraw pages are indistinguishable to retrieval.
        if title:
            text = f"{title}\n{text}"

        idx = counters.get(doc_id, 0)
        counters[doc_id] = idx + 1
        passage_id = f"{doc_id}:{idx:04d}"

        parent = full_text.get(doc_id, "")
        char_start = parent.find(text)
        if char_start == -1:
            char_start = 0

        passages.append(
            Passage(
                passage_id=passage_id,
                doc_id=doc_id,
                text=text,
                char_start=char_start,
                char_end=char_start + len(text),
                source_url=chunk.metadata.get("source_url", ""),
                captured_date=chunk.metadata.get("captured_date", ""),
                academic_year=chunk.metadata.get("academic_year"),
            )
        )
    return passages


def save_passages(passages: list[Passage], path: Path) -> None:
    """Write passages to ``path`` as JSONL (one JSON object per line)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for passage in passages:
            f.write(passage.model_dump_json() + "\n")


def load_passages(path: Path) -> list[Passage]:
    """Read a JSONL file of passages back into :class:`Passage` objects."""
    passages: list[Passage] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                passages.append(Passage.model_validate_json(line))
    return passages
