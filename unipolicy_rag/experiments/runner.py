"""Run the three configurations over the benchmark and persist answers.

Entry point: ``python -m unipolicy_rag.experiments.runner``.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..config import Settings, load_settings
from ..generation.generator import generate_rag, generate_standalone
from ..llm.base import LLMClient
from ..models import Answer, Passage, Question
from ..retrieval.base import Retriever
from ..retrieval.bm25 import BM25Retriever
from ..retrieval.dense import DenseRetriever


def build_retrievers(passages: list[Passage], settings: Settings) -> dict[str, Retriever]:
    """Build and index both retrievers over the shared passages."""
    bm25 = BM25Retriever()
    bm25.index(passages)

    dense = DenseRetriever(model_name=settings.embedding_model)
    dense.index(passages)

    return {"bm25": bm25, "dense": dense}


def run_question(
    question: Question,
    llm: LLMClient,
    retrievers: dict[str, Retriever],
    settings: Settings,
) -> tuple[list[Answer], list[dict]]:
    """Produce one Answer per configuration, plus the RAG retrieval results.

    The retrieval results (``question_id``, ``config``, ranked passages) are
    returned alongside the answers so ``Recall@k`` and RAGAS can be computed
    without re-running retrieval.
    """
    answers = [generate_standalone(llm, question, settings)]
    retrieval: list[dict] = []
    for config_name in ("bm25", "dense"):
        retrieved = retrievers[config_name].retrieve(question.text, settings.top_k)
        answers.append(generate_rag(llm, question, retrieved, config_name, settings))
        retrieval.append(
            {"question_id": question.question_id, "config": config_name, "passages": retrieved}
        )
    return answers, retrieval


def run_experiment(
    questions: list[Question],
    passages: list[Passage],
    llm: LLMClient,
    settings: Settings,
) -> tuple[list[Answer], list[dict]]:
    """Run every question through every configuration, returning answers + retrieval."""
    retrievers = build_retrievers(passages, settings)
    answers: list[Answer] = []
    retrieval: list[dict] = []
    for question in questions:
        q_answers, q_retrieval = run_question(question, llm, retrievers, settings)
        answers.extend(q_answers)
        retrieval.extend(q_retrieval)
    return answers, retrieval


def save_answers(answers: list[Answer], out_dir: Path) -> None:
    """Write answers to ``out_dir/{config}.jsonl`` (one file per config)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    by_config: dict[str, list[Answer]] = {}
    for answer in answers:
        by_config.setdefault(answer.config, []).append(answer)

    for config, items in by_config.items():
        with (out_dir / f"{config}.jsonl").open("w", encoding="utf-8") as f:
            for answer in items:
                f.write(answer.model_dump_json() + "\n")


def save_retrieval(records: list[dict], out_dir: Path) -> None:
    """Write retrieval results to ``out_dir/{config}.jsonl``.

    One JSON line per retrieved passage: ``question_id``, ``config``, and the
    :class:`RetrievedPassage` fields (``passage_id``, ``score``, ``rank``,
    ``text``). This is the input to Recall@k and RAGAS.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    by_config: dict[str, list[dict]] = {}
    for record in records:
        by_config.setdefault(record["config"], []).append(record)

    for config, recs in by_config.items():
        with (out_dir / f"{config}.jsonl").open("w", encoding="utf-8") as f:
            for rec in recs:
                for passage in rec["passages"]:
                    f.write(
                        json.dumps(
                            {
                                "question_id": rec["question_id"],
                                "config": config,
                                **passage.model_dump(),
                            }
                        )
                        + "\n"
                    )


def main() -> None:
    """CLI: load settings/questions/passages, build the LLM, run, save.

    Run via ``python -m unipolicy_rag.experiments.runner``.
    """
    from ..benchmark.questions import load_questions
    from ..ingestion.chunker import load_passages
    from ..llm import build_llm

    settings = load_settings()
    passages = load_passages(settings.passages_path)
    questions = load_questions(settings.questions_path)

    llm = build_llm(settings)
    answers, retrieval = run_experiment(questions, passages, llm, settings)
    save_answers(answers, settings.predictions_dir)
    save_retrieval(retrieval, settings.retrieval_dir)
    print(f"Saved {len(answers)} answers to {settings.predictions_dir}")
    print(f"Saved {len(retrieval)} retrieval records to {settings.retrieval_dir}")


if __name__ == "__main__":
    main()
