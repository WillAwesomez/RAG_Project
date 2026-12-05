"""Optional automated evaluation using RAGAS (LLM-as-judge).

RAGAS complements — but does not replace — human review. It computes
faithfulness, answer relevance, context precision, and context recall using an
LLM as judge. Requires an actual LLM client (not the mock) to be meaningful.

See: https://docs.ragas.io/
"""
from __future__ import annotations

from ..llm.base import LLMClient
from ..models import Answer, Question, RetrievedPassage


def build_ragas_records(
    questions: list[Question],
    answers: list[Answer],
    contexts: dict[str, list[RetrievedPassage]],
) -> list[dict]:
    """Assemble RAGAS input records: question, answer, contexts, and (optional)
    ground-truth for context_recall.

    Expected keys per record: ``question``, ``answer``, ``contexts`` (list of
    passage texts), and ``ground_truth`` (the reference answer) for metrics that
    need it. Skip standalone answers (they have no contexts).
    """
    raise NotImplementedError("TODO: build record dicts for RAG configs only")


def run_ragas(records: list[dict], llm: LLMClient, metrics: list[str]) -> pd.DataFrame:
    """Compute RAGAS metrics over the records and return a DataFrame.

    Implementation: build a HF ``Dataset.from_list(records)``, instantiate the
    requested metrics (map names -> RAGAS metric classes), and
    ``evaluate(dataset, metrics=..., llm=llm, embeddings=...)``. Wrap the result
    in a ``pandas.DataFrame``.
    See: https://docs.ragas.io/en/stable/getstarted/evaluation/
    """
    raise NotImplementedError("TODO: run RAGAS evaluate and return DataFrame")
