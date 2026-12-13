"""Collect policy pages from the web into ``data/raw/`` and build a manifest.

We deliberately keep the raw file untouched and record provenance (URL, date,
academic year) in ``data/manifest.csv`` so every answer stays citable and the
RQ3 temporal comparisons are reproducible.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import requests
from bs4 import BeautifulSoup
from datetime import datetime, timezone
import time

from ..models import SourceDocument


def fetch_page(url: str) -> tuple[int, str]:
    """Fetch ``url`` and return ``(status_code, html_text)``.

    Implementation:
      - ``requests.get(url, timeout=30, headers={"User-Agent": ...})``.
      - ``response.raise_for_status()`` then return ``(resp.status_code, resp.text)``.
      - Catch connection errors and return a non-200 status (e.g. 0) so the
        caller can skip rather than crash the whole collection run.
    """
    try:
        headers = {
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "en-US,en;q=0.9",
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
        }
        response = requests.get(url=url, timeout=30, headers=headers)
        response.raise_for_status()
        return (response.status_code, response.text)
    except requests.exceptions.HTTPError as err:
        print(f"HTTP error occurred: {err} (Status code: {response.status_code})")
    except requests.exceptions.RequestException as err:
        # Catches network-level errors like timeouts or DNS failures
        print(f"Network error occurred: {err}")
    return (0, "error")



def extract_main_text(html: str) -> str:
    """Extract readable prose from an HTML page, dropping nav/boilerplate.

    Implementation options (pick one, document your choice):
      - ``BeautifulSoup``: ``soup.get_text("\n")`` (crude but simple), or
        target the <main>/<article> element if present.
      - ``trafilatura.extract(html)`` (much better main-content extraction).
        See: https://trafilatura.readthedocs.io/
    """
    if not html or not html.strip():
        return ""

    soup = BeautifulSoup(html, "lxml")
    container = soup.find("main") or soup.find("article") or soup.body or soup

    for tag in container(["script", "style", "noscript", "nav", "header", "footer", "aside"]):
        tag.decompose()

    raw_text = container.get_text("\n")
    lines = [line.strip() for line in raw_text.splitlines()]
    return "\n".join(line for line in lines if line)
    


def save_raw(doc_id: str, content: str, fmt: str, out_dir: Path) -> Path:
    """Write raw content to ``out_dir/{doc_id}.{fmt}`` and return the path.

    Implementation: ``out_dir.mkdir(parents=True, exist_ok=True)`` then write
    the file (bytes for pdf, text for html/txt). Return the ``Path``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_fmt = fmt.lstrip(".").lower()
    out_path = out_dir / f"{doc_id}.{clean_fmt}"

    if clean_fmt == "pdf":
        data = content if isinstance(content, bytes) else content.encode("latin-1")
        out_path.write_bytes(data)
    else:
        text = content.decode("utf-8") if isinstance(content, bytes) else content
        out_path.write_text(text, encoding="utf-8")

    return out_path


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
    sources = []
    for doc_id, url in urls.items():
        status_code, html = fetch_page(url=url)
        if status_code == 0:
            print('ERROR: fetching page: ', url)
            continue
        main_text = extract_main_text(html=html)
        out_path = save_raw(doc_id=doc_id, content=main_text, fmt='text', out_dir=out_dir)
        captured_date =   datetime.now(timezone.utc).date().strftime("%Y-%m-%d")
        source = SourceDocument(doc_id=doc_id, file_format='text', file_path=str(out_path), source_url=url, captured_date=captured_date)
        sources.append(source)
        time.sleep(delay_s)
    
    return sources


def build_manifest(docs: list[SourceDocument], path: Path) -> None:
    """Write the list of :class:`SourceDocument` to a CSV at ``path``.

    Implementation: convert each doc to a dict via ``doc.model_dump()``, build
    a ``pandas.DataFrame``, ``df.to_csv(path, index=False)``.
    """
    
    df = pd.DataFrame([doc.model_dump() for doc in docs])
    
    df.to_csv(path_or_buf=path, index=False)

def load_manifest(path: Path) -> list[SourceDocument]:
    """Read the manifest CSV back into a list of :class:`SourceDocument`.

    Implementation: ``pd.read_csv(path)`` then ``SourceDocument(**row)`` per row.
    """
    
    df = pd.read_csv(path)
    sources = []
    for record in df.to_dict(orient="records"):
        # NaN (from empty CSV cells) must become None for `str | None` fields.
        row = {k: (None if pd.isna(v) else v) for k, v in record.items()}
        sources.append(SourceDocument(**row))
    return sources