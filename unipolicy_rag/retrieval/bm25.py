"""BM25 lexical (keyword) retrieval.

We wrap the ``rank_bm25`` library, hand-writing the tokenization and the
``index``/``retrieve`` plumbing so you see exactly how BM25 is used.

See: https://github.com/dorianbrown/rank_bm25
"""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from ..models import Passage, RetrievedPassage
from .base import Retriever

#: Keep lowercase words, numbers, and apostrophes (so "don't" stays one token).
_TOKEN_RE = re.compile(r"[a-z0-9']+")


class BM25Retriever(Retriever):
    """BM25 keyword retrieval over passages."""

    def __init__(self) -> None:
        self._passages: list[Passage] = []
        self._bm25: BM25Okapi | None = None

    def _tokenize(self, text: str) -> list[str]:
        return _TOKEN_RE.findall(text.lower())

    def index(self, passages: list[Passage]) -> None:
        self._passages = passages
        corpus = [self._tokenize(p.text) for p in passages]
        self._bm25 = BM25Okapi(corpus)

    def retrieve(self, query: str, k: int) -> list[RetrievedPassage]:
        if self._bm25 is None:
            raise RuntimeError("index() must be called before retrieve()")

        scores = self._bm25.get_scores(self._tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]

        results: list[RetrievedPassage] = []
        for rank, idx in enumerate(order, start=1):
            passage = self._passages[idx]
            results.append(
                RetrievedPassage(
                    passage_id=passage.passage_id,
                    score=float(scores[idx]),
                    rank=rank,
                    text=passage.text,
                )
            )
        return results
