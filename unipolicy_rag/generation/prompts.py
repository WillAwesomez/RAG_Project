"""Prompt templates for the three configurations.

Keeping these in one file guarantees the standalone and RAG configs share the
same instruction format (a controlled-comparison requirement from the proposal).
"""
from __future__ import annotations

from ..models import Question, RetrievedPassage

#: System instruction shared by all configs. It must (a) forbid inventing
#: policy details, (b) require explicit abstention when evidence is missing,
#: and (c) require citing source passages by id when using retrieval.
SYSTEM_INSTRUCTION = (
    "You are a research assistant that answers university policy questions to "
    "the best of your knowledge. Answer the question directly. If you are "
    "uncertain, say so rather than fabricating specific policy details."
)

#: Extra instruction appended for RAG configs (citation + grounding rules).
RAG_SYSTEM_INSTRUCTION = (
    "Answer using only the retrieved passages. Cite every factual claim with "
    "the passage id in brackets, e.g. [p0001]. If the passages do not support "
    "an answer, say so explicitly."
)


def build_standalone_prompt(question: Question) -> str:
    """Build the user prompt for the no-retrieval configuration."""
    return f"Question: {question.text}\nAnswer:"


def format_passages(passages: list[RetrievedPassage]) -> str:
    """Render retrieved passages into a citable text block.

    Each passage is emitted as ``[passage_id] text`` so the model can cite the
    id back in brackets.
    """
    return "\n\n".join(f"[{p.passage_id}] {p.text}" for p in passages)


def build_rag_prompt(question: Question, passages: list[RetrievedPassage]) -> str:
    """Build the user prompt for both RAG configurations."""
    return (
        f"Question: {question.text}\n\n"
        f"Relevant passages:\n{format_passages(passages)}\n\n"
        "Answer the question using only the passages above and cite "
        "supporting passage ids in brackets."
    )
