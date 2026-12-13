"""Run the three configurations over the benchmark and persist answers.

Entry point: ``python -m unipolicy_rag.experiments.runner``.
"""
from __future__ import annotations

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
) -> list[Answer]:
    """Produce one Answer per configuration for a single question."""
    answers = [generate_standalone(llm, question, settings)]
    for config_name in ("bm25", "dense"):
        retrieved = retrievers[config_name].retrieve(question.text, settings.top_k)
        answers.append(generate_rag(llm, question, retrieved, config_name, settings))
    return answers


def run_experiment(
    questions: list[Question],
    passages: list[Passage],
    llm: LLMClient,
    settings: Settings,
) -> list[Answer]:
    """Run every question through every configuration."""
    retrievers = build_retrievers(passages, settings)
    answers: list[Answer] = []
    for question in questions:
        answers.extend(run_question(question, llm, retrievers, settings))
    return answers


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


def main() -> None:
    """CLI: load settings/questions/passages, build a mock LLM, run, save.

    Run via ``python -m unipolicy_rag.experiments.runner``.
    """
    from ..benchmark.questions import load_questions
    from ..ingestion.chunker import load_passages
    from ..llm.mock import MockLLMClient

    settings = load_settings()
    passages = load_passages(settings.passages_path)
    questions = load_questions(settings.questions_path)

    llm = MockLLMClient()
    answers = run_experiment(questions, passages, llm, settings)
    save_answers(answers, settings.predictions_dir)
    print(f"Saved {len(answers)} answers to {settings.predictions_dir}")


if __name__ == "__main__":
    main()
