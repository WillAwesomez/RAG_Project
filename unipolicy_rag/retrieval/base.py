"""Common retriever interface."""
from __future__ import annotations

from abc import ABC, abstractmethod

from ..models import Passage, RetrievedPassage


class Retriever(ABC):
    """A retriever builds an index over passages, then ranks them for a query.

    Both implementations must operate on the *same* ``list[Passage]`` and
    return the same ``k`` results so the comparison is controlled.
    """

    @abstractmethod
    def index(self, passages: list[Passage]) -> None:
        """Precompute whatever the retriever needs from ``passages``.

        BM25 precomputes tokenized documents; dense precomputes embeddings.
        Called once before any ``retrieve``.
        """
        raise NotImplementedError

    @abstractmethod
    def retrieve(self, query: str, k: int) -> list[RetrievedPassage]:
        """Return the top-``k`` passages ranked by relevance to ``query``.

        Results must be sorted best-first with 1-based ``rank`` and a numeric
        ``score`` (higher = more relevant for both implementations).
        """
        raise NotImplementedError
