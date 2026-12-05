"""BM25 lexical (keyword) retrieval.

We wrap the ``rank_bm25`` library, hand-writing the tokenization and the
``index``/``retrieve`` plumbing so you see exactly how BM25 is used.

See: https://github.com/dorianbrown/rank_bm25
"""
from __future__ import annotations

from ..models import Passage, RetrievedPassage
from .base import Retriever


class BM25Retriever(Retriever):
    """BM25 keyword retrieval over passages."""

    def __init__(self) -> None:
        """Create an empty retriever; call :meth:`index` before :meth:`retrieve`.

        Implementation: store ``self._passages: list[Passage] = []`` and
        ``self._bm25 = None``.
        """
        ...

    def _tokenize(self, text: str) -> list[str]:
        """Tokenize text into lowercase word tokens.

        Implementation: ``re.findall(r"[a-z0-9']+", text.lower())`` is a simple,
        dependency-free choice. For better accuracy you may use ``nltk`` word
        tokenization + stopword removal — document your choice.
        """
        raise NotImplementedError("TODO: lowercase and split into word tokens")

    def index(self, passages: list[Passage]) -> None:
        """Build the BM25 index from ``passages``.

        Implementation:
          - ``self._passages = passages``.
          - ``corpus = [self._tokenize(p.text) for p in passages]``.
          - ``self._bm25 = BM25Okapi(corpus)``.
        """
        raise NotImplementedError("TODO: tokenize corpus and build BM25Okapi")

    def retrieve(self, query: str, k: int) -> list[RetrievedPassage]:
        """Return top-``k`` passages by BM25 score.

        Implementation:
          - ``scores = self._bm25.get_scores(self._tokenize(query))``.
          - ``top_idx = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]``.
          - Build a :class:`RetrievedPassage` per index with ``rank`` (1-based),
            ``score``, ``passage_id``, and ``text``.
        """
        raise NotImplementedError("TODO: score query and map top-k to RetrievedPassage")
