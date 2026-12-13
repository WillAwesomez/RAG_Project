"""A deterministic placeholder LLM so the pipeline runs end-to-end before a
real provider is chosen.

The mock returns a fixed string so downstream parsing (citations, abstention)
and the experiment runner can be tested with zero cost and zero API key.
"""
from __future__ import annotations

from .base import LLMClient

#: A fixed, clearly-marked, non-refusing answer (no abstention keywords).
_MOCK_ANSWER = "The university policy allows students to withdraw from a course within the published deadline."


class MockLLMClient(LLMClient):
    """Returns a canned answer regardless of input.

    Useful for testing the plumbing (runner, parsing, eval) before wiring a
    real model. Replace with a concrete client once the provider is chosen.
    """

    def __init__(self) -> None:
        self._answer = _MOCK_ANSWER

    @property
    def name(self) -> str:
        return "mock"

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        return self._answer
