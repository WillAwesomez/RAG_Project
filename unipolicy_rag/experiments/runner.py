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
    """Build and index both retrievers over the shared passages.

    Returns ``{"bm25": BM25Retriever, "dense": DenseRetriever}`` with each
    already ``index()``-ed.
    """
    raise NotImplementedError("TODO: instantiate, index, and return both retrievers")


def run_question(
    question: Question,
    llm: LLMClient,
    retrievers: dict[str, Retriever],
    settings: Settings,
) -> list[Answer]:
    """Produce one Answer per configuration for a single question.

    Implementation:
      - standalone: ``generate_standalone(llm, question, settings)``.
      - bm25: ``retrievers["bm25"].retrieve(question.text, settings.top_k)``
        then ``generate_rag(...)``; same for dense.
      - Return the three Answers in a list.
    """
    raise NotImplementedError("TODO: run all three configs for one question")


def run_experiment(
    questions: list[Question],
    passages: list[Passage],
    llm: LLMClient,
    settings: Settings,
) -> list[Answer]:
    """Run every question through every configuration.

    Implementation: build retrievers once, then loop questions calling
    :func:`run_question`, flattening the per-question lists into one list.
    """
    raise NotImplementedError("TODO: loop questions, flatten answers")


def save_answers(answers: list[Answer], out_dir: Path) -> None:
    """Write answers to ``out_dir/{config}.jsonl`` (one file per config)."""
    raise NotImplementedError("TODO: group by config and write JSONL")


def main() -> None:
    """CLI: load settings/questions/passages, build an LLM (mock for now),
    run the experiment, and save answers.

    Run via ``python -m unipolicy_rag.experiments.runner``.
    """
    raise NotImplementedError("TODO: wire everything together")
