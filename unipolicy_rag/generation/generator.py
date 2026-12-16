"""Turn prompts into structured :class:`Answer` objects.

This is where we (a) pick the right prompt per config, (b) call the LLM, and
(c) post-process the raw text into citations and an abstention flag.
"""
from __future__ import annotations

import re
import time

from ..config import Settings
from ..llm.base import LLMClient
from ..models import Answer, ConfigName, Question, RetrievedPassage
from . import prompts

#: Refusal patterns that indicate the model declined to answer.
#: ``don.t`` matches both the straight (') and curly ('') apostrophe the model emits.
_ABSTENTION_RE = re.compile(
    r"do not know|don.t know|cannot (answer|determine)|insufficient (information|evidence)|"
    r"unable to answer|no relevant information|not enough information|"
    r"do not (mention|provide|state|describe|specify|cover|contain|include)",
    re.IGNORECASE,
)

#: Matches any bracket-wrapped token; we then filter to real passage ids.
_CITATION_RE = re.compile(r"\[([^\]]+)\]")


def generate_standalone(llm: LLMClient, question: Question, settings: Settings) -> Answer:
    """Generate an answer with no retrieval."""
    prompt = prompts.build_standalone_prompt(question)
    start = time.perf_counter()
    text = llm.generate(prompt, system=prompts.SYSTEM_INSTRUCTION)
    latency_ms = (time.perf_counter() - start) * 1000

    return Answer(
        question_id=question.question_id,
        config="standalone",
        text=text,
        citations=[],
        abstained=detect_abstention(text),
        latency_ms=latency_ms,
        model=llm.name,
    )


def generate_rag(
    llm: LLMClient,
    question: Question,
    passages: list[RetrievedPassage],
    config_name: ConfigName,
    settings: Settings,
) -> Answer:
    """Generate an answer grounded in ``passages`` for a RAG config."""
    prompt = prompts.build_rag_prompt(question, passages)
    start = time.perf_counter()
    text = llm.generate(prompt, system=prompts.RAG_SYSTEM_INSTRUCTION)
    latency_ms = (time.perf_counter() - start) * 1000

    return Answer(
        question_id=question.question_id,
        config=config_name,
        text=text,
        citations=extract_citations(text, passages),
        abstained=detect_abstention(text),
        latency_ms=latency_ms,
        model=llm.name,
    )


def detect_abstention(text: str) -> bool:
    """Return True if the answer refuses/declines to answer."""
    return bool(_ABSTENTION_RE.search(text or ""))


def extract_citations(text: str, passages: list[RetrievedPassage]) -> list[str]:
    """Pull cited passage ids out of the answer text.

    Keeps only bracket tokens that match a retrieved passage id, and
    de-duplicates while preserving order.
    """
    valid_ids = {p.passage_id for p in passages}
    cited: list[str] = []
    for raw in _CITATION_RE.findall(text or ""):
        if raw in valid_ids and raw not in cited:
            cited.append(raw)
    return cited
