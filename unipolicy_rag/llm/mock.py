"""A deterministic placeholder LLM so the pipeline runs end-to-end before a
real provider is chosen.

The mock returns a fixed string so downstream parsing (citations, abstention)
and the experiment runner can be tested with zero cost and zero API key.
"""
from __future__ import annotations

from .base import LLMClient


class MockLLMClient(LLMClient):
    """Returns a canned, clearly-marked answer regardless of input.

    Useful for testing the plumbing (runner, parsing, eval) before wiring a
    real model. Replace with a concrete client in Stage 2.
    """

    def __init__(self) -> None:
        ...

    @property
    def name(self) -> str:
        raise NotImplementedError("TODO: return a label like 'mock'")

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        """Return a fixed placeholder string (no real generation)."""
        raise NotImplementedError(
            "TODO: return a fixed string that downstream code can parse as a non-abstained answer"
        )
