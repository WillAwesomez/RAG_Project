"""LLM client abstraction + factory.

The pipeline depends only on :class:`~unipolicy_rag.llm.base.LLMClient`, so a
provider can be swapped without touching retrieval or generation code. Use
:func:`build_llm` to construct whichever provider :class:`Settings` names.
"""
from __future__ import annotations

import os

from dotenv import load_dotenv

from ..config import Settings
from .base import LLMClient


def build_llm(settings: Settings) -> LLMClient:
    """Return the LLM client named by ``settings.llm_provider``.

    ``"deepseek"`` reads ``DEEPSEEK_API_KEY`` from the environment (or a ``.env``
    file) and falls back to the mock if the key is absent, so the pipeline still
    runs for plumbing tests without any credentials.
    """
    load_dotenv()  # load a local .env into os.environ if present

    if settings.llm_provider == "deepseek":
        if not os.environ.get("DEEPSEEK_API_KEY"):
            print("WARNING: DEEPSEEK_API_KEY not set — falling back to MockLLMClient.")
            from .mock import MockLLMClient

            return MockLLMClient()

        from .deepseek import DeepSeekLLMClient

        return DeepSeekLLMClient(
            model=settings.deepseek_model,
            base_url=settings.deepseek_base_url,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )

    from .mock import MockLLMClient

    return MockLLMClient()
