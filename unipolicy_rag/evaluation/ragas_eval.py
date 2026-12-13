"""Optional automated evaluation using RAGAS (LLM-as-judge).

RAGAS complements — but does not replace — human review. It computes
faithfulness, answer relevance, context precision, and context recall using an
LLM as judge. Requires a real LLM (not the mock) and the heavy ``ragas``/
``datasets`` dependencies, which are imported lazily.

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
    """Assemble RAGAS input records: question, answer, contexts, ground truth.

    ``contexts`` is keyed by ``question_id`` — pass the retrieved passages for a
    single RAG config's run when evaluating that config. Standalone answers
    (which have no contexts) are skipped.
    """
    q_by_id = {q.question_id: q for q in questions}
    records: list[dict] = []
    for a in answers:
        if a.config == "standalone":
            continue
        q = q_by_id.get(a.question_id)
        if q is None:
            continue
        ctx = contexts.get(a.question_id, [])
        records.append(
            {
                "question": q.text,
                "answer": a.text,
                "contexts": [p.text for p in ctx],
                "ground_truth": q.reference_answer,
            }
        )
    return records


def run_ragas(records: list[dict], llm: LLMClient, metrics: list[str]) -> "pd.DataFrame":
    """Compute RAGAS metrics over the records and return a DataFrame.

    Targets the classic ``ragas.evaluate(dataset, metrics=[...])`` interface.
    The exact import surface varies across ragas versions (0.4.x additionally
    requires LLM/embedding wrappers), so this is best-effort and should be
    verified against the installed ``ragas`` version.
    """
    try:
        from datasets import Dataset
        import ragas
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError as e:  # pragma: no cover - heavy optional deps
        raise ImportError(
            "RAGAS evaluation requires the heavy 'ragas'/'datasets' packages. "
            "Install them (or run the full requirements.txt) before using this."
        ) from e

    metric_map = {
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
        "context_precision": context_precision,
        "context_recall": context_recall,
    }
    selected = [metric_map[m] for m in metrics if m in metric_map]

    dataset = Dataset.from_list(records)
    result = ragas.evaluate(dataset, metrics=selected)
    return result.to_pandas()
