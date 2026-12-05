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
    "You are a research assistant that answers university policy questions "
    "using only the information provided. If the provided information is "
    "insufficient, say you do not know rather than guessing."
)

#: Extra instruction appended for RAG configs (citation + grounding rules).
RAG_SYSTEM_INSTRUCTION = (
    "Answer using only the retrieved passages. Cite every factual claim with "
    "the passage id in brackets, e.g. [p0001]. If the passages do not support "
    "an answer, say so explicitly."
)


def build_standalone_prompt(question: Question) -> str:
    """Build the user prompt for the no-retrieval configuration.

    Implementation: return just the question text (optionally prefixed with a
    one-line task header). No passages are included.
    """
    raise NotImplementedError("TODO: return a prompt containing only the question")


def format_passages(passages: list[RetrievedPassage]) -> str:
    """Render retrieved passages into a numbered, citable text block.

    Implementation: for each passage, emit a line like
    ``[id] text`` (using the passage's ``passage_id``) separated by blank lines.
    The id is what the model will cite back in brackets.
    """
    raise NotImplementedError("TODO: render [id] text blocks")


def build_rag_prompt(question: Question, passages: list[RetrievedPassage]) -> str:
    """Build the user prompt for both RAG configurations.

    Implementation: combine the question text with :func:`format_passages`, and
    add a closing line like "Answer the question and cite supporting passage ids."
    """
    raise NotImplementedError("TODO: combine question + passages + cite instruction")
