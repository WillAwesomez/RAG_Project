"""LLM client abstraction.

The provider (Claude / OpenAI / local) is intentionally undecided. Everything
downstream depends only on :class:`~unipolicy_rag.llm.base.LLMClient`, so we
can plug in a real client later without touching the pipeline.
"""
