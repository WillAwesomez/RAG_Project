"""Turn prompts into structured :class:`Answer` objects.

This is where we (a) pick the right prompt per config, (b) call the LLM, and
(c) post-process the raw text into citations and an abstention flag.
"""
from __future__ import annotations

import re
import time

from ..config import Settings
from ..llm.base import LLMClient
from ..models import Answer, Question, RetrievedPassage
from . import prompts


def generate_standalone(llm: LLMClient, question: Question, settings: Settings) -> Answer:
    """Generate an answer with no retrieval.

    Implementation:
      - ``prompts.build_standalone_prompt(question)``.
      - Time the ``llm.generate(prompt, system=prompts.SYSTEM_INSTRUCTION)`` call.
      - Build an :class:`Answer` with ``config="standalone"``, ``abstained``
        from :func:`detect_abstention`, and empty ``citations``.
    """
    raise NotImplementedError("TODO: generate and wrap in Answer")


def generate_rag(
    llm: LLMClient,
    question: Question,
    passages: list[RetrievedPassage],
    config_name: str,
    settings: Settings,
) -> Answer:
    """Generate an answer grounded in ``passages`` for a RAG config.

    Implementation:
      - ``prompts.build_rag_prompt(question, passages)``.
      - Call the LLM with ``system=prompts.RAG_SYSTEM_INSTRUCTION``, timed.
      - Extract citations via :func:`extract_citations` and abstention via
        :func:`detect_abstention`, then build the :class:`Answer`.
    """
    raise NotImplementedError("TODO: generate, extract citations, build Answer")


def detect_abstention(text: str) -> bool:
    """Return True if the answer refuses/declines to answer.

    Implementation: match simple refusal patterns, e.g. a case-insensitive
    regex like ``"do not know|don't know|cannot (answer|determine)|insufficient"``.
    Keep it simple; tune once you see real model output.
    """
    raise NotImplementedError("TODO: regex/heuristic refusal detection")


def extract_citations(text: str, passages: list[RetrievedPassage]) -> list[str]:
    """Pull cited passage ids out of the answer text.

    Implementation: use a regex to find bracket ids matching the passage-id
    format (e.g. ``p0001``), keep only ids present in ``passages``, and
    de-duplicate while preserving order.
    """
    raise NotImplementedError("TODO: regex citation ids, filter to retrieved set")
