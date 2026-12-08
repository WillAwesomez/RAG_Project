"""Data models shared across the pipeline.

Pydantic models give us validation + JSON (de)serialization for free, which
is what we use to persist passages, questions, answers, and eval results as
JSONL files. Every model maps directly to a row in one of those files.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

FileFormat = Literal["html", "pdf", "text"]
ConfigName = Literal["standalone", "bm25", "dense"]
QuestionCategory = Literal["fact", "exception", "paraphrase", "insufficient", "temporal"]


class SourceDocument(BaseModel):
    """One collected policy page (or one historical version of it).

    ``academic_year`` is what lets us build the RQ3 "temporally valid but
    outdated" traps — keep one SourceDocument per (page, academic year).
    """

    doc_id: str
    title: str | None = None
    source_url: str
    file_path: str
    file_format: FileFormat
    captured_date: str  # ISO date "YYYY-MM-DD"
    academic_year: str | None = None  # e.g. "2023-2024"
    publisher: str | None = None


class Passage(BaseModel):
    """A single chunk of text indexed by both retrievers."""

    passage_id: str
    doc_id: str
    text: str
    char_start: int  # offset into the original document
    char_end: int
    source_url: str
    captured_date: str
    academic_year: str | None = None


class Question(BaseModel):
    """One curated benchmark question + its gold answer."""

    question_id: str
    text: str
    category: QuestionCategory
    reference_answer: str
    evidence_sufficient: bool  # False -> system should abstain
    supporting_passage_ids: list[str] = Field(default_factory=list)
    academic_year: str | None = None  # set for temporal questions
    is_yes_no: bool = False


class RetrievedPassage(BaseModel):
    """A passage returned by a retriever, with its relevance score and rank."""

    passage_id: str
    score: float
    rank: int  # 1-based position in the result list
    text: str


class Answer(BaseModel):
    """A generated answer for one question under one configuration."""

    question_id: str
    config: ConfigName
    text: str
    citations: list[str] = Field(default_factory=list)  # passage_ids
    abstained: bool = False
    latency_ms: float | None = None
    model: str = "unset"  # filled once the real LLM provider is chosen


class EvalResult(BaseModel):
    """Scored outcome for one (question, config) pair."""

    question_id: str
    config: ConfigName
    recall_at_k: float | None = None  # RAG configs only; 1.0 if any gold passage retrieved
    correct: bool | None = None
    citation_supported: bool | None = None
    abstain_ok: bool | None = None  # True if abstained exactly when evidence is insufficient
    error_type: str | None = None  # "temporal" | "unsupported_factual" | None
    note: str = ""
