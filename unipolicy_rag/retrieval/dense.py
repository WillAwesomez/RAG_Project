"""Dense semantic retrieval via sentence embeddings + cosine similarity.

We use ``sentence-transformers`` to embed passages and queries, then rank by
cosine similarity with plain numpy (the corpus is small, so no vector DB).

``sentence_transformers`` (which pulls in torch) is imported lazily inside
``__init__`` so this module — and everything that imports it — stays importable
without the heavy ML dependencies installed.

See: https://www.sbert.net/ · model: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
"""
from __future__ import annotations

import numpy as np

from ..models import Passage, RetrievedPassage
from .base import Retriever


class DenseRetriever(Retriever):
    """Embedding-based retrieval over passages."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        self._passages: list[Passage] = []
        self._matrix: np.ndarray | None = None

    def _embed(self, texts: list[str]) -> np.ndarray:
        # normalize_embeddings makes cosine similarity equal a dot product.
        embeddings = self._model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(embeddings)

    def index(self, passages: list[Passage]) -> None:
        self._passages = passages
        self._matrix = self._embed([p.text for p in passages])

    def retrieve(self, query: str, k: int) -> list[RetrievedPassage]:
        if self._matrix is None:
            raise RuntimeError("index() must be called before retrieve()")

        q = self._embed([query])[0]
        scores = self._matrix @ q  # dot product == cosine (normalized embeddings)
        top_idx = np.argsort(-scores)[:k]

        results: list[RetrievedPassage] = []
        for rank, idx in enumerate(top_idx, start=1):
            passage = self._passages[int(idx)]
            results.append(
                RetrievedPassage(
                    passage_id=passage.passage_id,
                    score=float(scores[idx]),
                    rank=rank,
                    text=passage.text,
                )
            )
        return results
