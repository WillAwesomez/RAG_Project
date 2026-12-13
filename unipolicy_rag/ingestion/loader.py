"""Load raw files into LangChain ``Document`` objects.

We use LangChain's ``Document`` type for scaffolding (the "hybrid" decision),
then hand off to our own chunker/retrievers. Each loader returns a ``Document``
carrying ``page_content`` + ``metadata`` (doc_id, source_url, academic_year, ...).
"""
from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader

from ..models import SourceDocument


def load_raw_document(doc: SourceDocument) -> Document:
    """Dispatch to the right loader based on ``doc.file_format``.

    Returns a LangChain ``Document`` whose metadata carries the provenance
    fields the chunker will copy onto each :class:`Passage`.
    """
    path = Path(doc.file_path)
    if doc.file_format == "html":
        text = load_html(path)
    elif doc.file_format == "pdf":
        text = load_pdf(path)
    else:
        text = load_text(path)

    return Document(
        page_content=text,
        metadata={
            "doc_id": doc.doc_id,
            "title": doc.title,
            "source_url": doc.source_url,
            "captured_date": doc.captured_date,
            "academic_year": doc.academic_year,
            "publisher": doc.publisher,
        },
    )


def load_html(path: Path) -> str:
    """Extract readable prose from an HTML file.

    Reuses the collector's main-text extraction so the logic lives in one place.
    """
    from .collector import extract_main_text

    raw = path.read_text(encoding="utf-8", errors="ignore")
    return extract_main_text(raw)


def load_pdf(path: Path) -> str:
    """Extract text from a PDF file via LangChain's PyPDFLoader.

    PyPDFLoader is imported lazily so the module stays importable without the
    heavy ``langchain-community``/``pypdf`` dependencies. PDF extraction quality
    is a known risk (see plan.md §11) — spot-check the output.
    """

    loader = PyPDFLoader(str(path))
    pages = loader.load()
    return "\n\n".join(page.page_content for page in pages)


def load_text(path: Path) -> str:
    """Read a plain-text file's contents."""
    return path.read_text(encoding="utf-8", errors="ignore")
