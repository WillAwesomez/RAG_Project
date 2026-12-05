"""Collect policy pages from the web into ``data/raw/`` and build a manifest.

We deliberately keep the raw file untouched and record provenance (URL, date,
academic year) in ``data/manifest.csv`` so every answer stays citable and the
RQ3 temporal comparisons are reproducible.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..models import SourceDocument


def fetch_page(url: str) -> tuple[int, str]:
    """Fetch ``url`` and return ``(status_code, html_text)``.

    Implementation:
      - ``requests.get(url, timeout=30, headers={"User-Agent": ...})``.
      - ``response.raise_for_status()`` then return ``(resp.status_code, resp.text)``.
      - Catch connection errors and return a non-200 status (e.g. 0) so the
        caller can skip rather than crash the whole collection run.
    """
    raise NotImplementedError("TODO: fetch with requests")


def extract_main_text(html: str) -> str:
    """Extract readable prose from an HTML page, dropping nav/boilerplate.

    Implementation options (pick one, document your choice):
      - ``BeautifulSoup``: ``soup.get_text("\n")`` (crude but simple), or
        target the <main>/<article> element if present.
      - ``trafilatura.extract(html)`` (much better main-content extraction).
        See: https://trafilatura.readthedocs.io/
    """
    raise NotImplementedError("TODO: extract text")


def save_raw(doc_id: str, content: str, fmt: str, out_dir: Path) -> Path:
    """Write raw content to ``out_dir/{doc_id}.{fmt}`` and return the path.

    Implementation: ``out_dir.mkdir(parents=True, exist_ok=True)`` then write
    the file (bytes for pdf, text for html/txt). Return the ``Path``.
    """
    raise NotImplementedError("TODO: write file and return path")


def collect_documents(urls: dict[str, str], out_dir: Path, *, delay_s: float = 1.0) -> list[SourceDocument]:
    """Fetch each URL, save it raw, and return a provisional manifest.

    Args:
        urls: mapping ``doc_id -> url`` (you assign meaningful ids by hand).
        out_dir: where raw files are written.
        delay_s: polite delay between requests.

    Implementation:
      - For each ``(doc_id, url)``: ``fetch_page``, ``extract_main_text``,
        ``save_raw``, and build a :class:`SourceDocument` (leave
        ``academic_year``/``publisher``/``title`` as None; fill them by hand
        later). ``time.sleep(delay_s)`` between requests.
      - Skip and record failures; do not crash on one bad URL.
    """
    raise NotImplementedError("TODO: loop over urls and build SourceDocuments")


def build_manifest(docs: list[SourceDocument], path: Path) -> None:
    """Write the list of :class:`SourceDocument` to a CSV at ``path``.

    Implementation: convert each doc to a dict via ``doc.model_dump()``, build
    a ``pandas.DataFrame``, ``df.to_csv(path, index=False)``.
    """
    raise NotImplementedError("TODO: model_dump -> DataFrame -> to_csv")


def load_manifest(path: Path) -> list[SourceDocument]:
    """Read the manifest CSV back into a list of :class:`SourceDocument`.

    Implementation: ``pd.read_csv(path)`` then ``SourceDocument(**row)`` per row.
    """
    raise NotImplementedError("TODO: read CSV and rehydrate models")
