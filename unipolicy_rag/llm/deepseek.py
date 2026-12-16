"""DeepSeek LLM client.

DeepSeek exposes an OpenAI-compatible chat API at ``https://api.deepseek.com``,
so we reuse the ``openai`` SDK with a custom ``base_url``. This keeps the
pipeline unchanged: only :meth:`generate` needs to exist.

See: https://api-docs.deepseek.com/
"""
from __future__ import annotations

import os

from openai import OpenAI

from .base import LLMClient


class DeepSeekLLMClient(LLMClient):
    """Calls the DeepSeek chat API through the OpenAI SDK."""

    def __init__(
        self,
        model: str = "deepseek-flash",
        base_url: str = "https://api.deepseek.com",
        temperature: float = 0.0,
        max_tokens: int = 512,
        api_key: str | None = None,
        max_retries: int = 3,
    ) -> None:
        self._api_key = api_key or os.environ.get("DEEPSEEK_API_KEY")
        if not self._api_key:
            raise ValueError(
                "DEEPSEEK_API_KEY is not set. Put it in a .env file (see .env.example) "
                "or export it in your shell."
            )
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._max_retries = max_retries
        self._client = OpenAI(api_key=self._api_key, base_url=base_url)

    @property
    def name(self) -> str:
        return self._model

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        """Return the completion for ``prompt`` (with optional system message).

        deepseek-flash occasionally returns empty content, so we retry a few
        times when the completion is blank. This keeps a single transient empty
        response from producing an empty answer.
        """
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        last_empty = ""
        for _ in range(self._max_retries):
            response = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
            )
            text = (response.choices[0].message.content or "").strip()
            if text:
                return text
            last_empty = text

        return last_empty
