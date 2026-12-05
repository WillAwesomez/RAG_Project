"""Provider-agnostic LLM interface.

The whole experiment talks to an LLM only through :class:`LLMClient`, so the
standalone / BM25 / dense configurations are identical except for retrieval.
"""
from __future__ import annotations

from abc import ABC, abstractmethod


class LLMClient(ABC):
    """Minimal interface any LLM provider must satisfy.

    To add a real provider later, subclass and implement :meth:`generate`:

      - Anthropic Claude: use the ``anthropic`` SDK, ``client.messages.create``.
        (See the `claude-api` skill in this environment.)
      - OpenAI: use the ``openai`` SDK, ``client.chat.completions.create``.
      - Local (Ollama): POST to ``http://localhost:11434/api/chat``.

    Keep decoding settings (temperature, max tokens) read from ``Settings`` so
    all three configurations stay controlled.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable model/provider name recorded on every Answer."""
        raise NotImplementedError

    @abstractmethod
    def generate(self, prompt: str, *, system: str | None = None) -> str:
        """Return the model's text completion for ``prompt``.

        Args:
            prompt: The full user message (question, and for RAG the passages).
            system: Optional system instruction (abstention + citation rules).

        Returns:
            The raw completion text as a string.
        """
        raise NotImplementedError
