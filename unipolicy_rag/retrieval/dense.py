"""Dense semantic retrieval via sentence embeddings + cosine similarity.

We use ``sentence-transformers`` to embed passages and queries, then rank by
cosine similarity with plain numpy (the corpus is small, so no vector DB).

See: https://www.sbert.net/ · model: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
"""
from __future__ import annotations

import numpy as np

from ..models import Passage, RetrievedPassage
from .base import Retriever


class DenseRetriever(Retriever):
    """Embedding-based retrieval over passages."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        """Create a retriever and load the embedding model.

        Implementation:
          - ``from sentence_transformers import SentenceTransformer``.
          - ``self._model = SentenceTransformer(model_name)``.
          - ``self._passages: list[Passage] = []`` and ``self._matrix = None``.
        """
        ...

    def _embed(self, texts: list[str]) -> np.ndarray:
        """Embed a list of texts into a 2D float array of shape (n, dim).

        Implementation: ``self._model.encode(texts, normalize_embeddings=True,
        convert_to_numpy=True)``. Normalizing makes cosine similarity equal to
        a simple dot product.
        """
        raise NotImplementedError("TODO: encode and normalize embeddings")

    def index(self, passages: list[Passage]) -> None:
        """Embed all passages and store the matrix.

        Implementation: ``self._passages = passages`` then
        ``self._matrix = self._embed([p.text for p in passages])``.
        """
        raise NotImplementedError("TODO: embed corpus into a matrix")

    def retrieve(self, query: str, k: int) -> list[RetrievedPassage]:
        """Return top-``k`` passages by cosine similarity to the query.

        Implementation:
          - ``q = self._embed([query])[0]``.
          - ``scores = self._matrix @ q`` (valid because embeddings are
            L2-normalized).
          - Take top-``k`` indices (``np.argsort(-scores)[:k]``) and build
            :class:`RetrievedPassage` objects with 1-based rank.
        """
        raise NotImplementedError("TODO: dot product, argsort top-k, map to RetrievedPassage")
