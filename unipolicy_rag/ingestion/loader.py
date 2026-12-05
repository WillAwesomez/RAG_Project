"""Load raw files into LangChain ``Document`` objects.

We use LangChain loaders for scaffolding (the "hybrid" decision), then hand off
to our own chunker/retrievers. Each loader returns a ``Document`` carrying
``page_content`` + ``metadata`` (doc_id, source_url, academic_year, ...).
"""
from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document

from ..models import SourceDocument


def load_raw_document(doc: SourceDocument) -> Document:
    """Dispatch to the right loader based on ``doc.file_format``.

    Implementation: a small if/elif on ``doc.file_format`` calling
    :func:`load_html`, :func:`load_pdf`, or :func:`load_text`, then stamp
    ``doc_id``/``source_url``/``academic_year``/``captured_date`` into
    ``metadata`` before returning.
    """
    raise NotImplementedError("TODO: dispatch by file_format and attach metadata")


def load_html(path: Path) -> str:
    """Extract text from an HTML file.

    Implementation: reuse ``collector.extract_main_text`` on the file contents,
    or a LangChain ``UnstructuredHTMLLoader``/``BSHTMLLoader``.
    """
    raise NotImplementedError("TODO: return extracted text")


def load_pdf(path: Path) -> str:
    """Extract text from a PDF file.

    Implementation: LangChain ``PyPDFLoader(path)`` -> ``loader.load()`` and join
    page texts. Note PDF extraction quality is a known risk (see plan.md §11);
    spot-check the output.
    See: https://python.langchain.com/docs/integrations/document_loaders/pypdfloader/
    """
    raise NotImplementedError("TODO: extract text via PyPDFLoader")


def load_text(path: Path) -> str:
    """Read a plain-text file's contents."""
    raise NotImplementedError("TODO: Path.read_text(encoding='utf-8')")
