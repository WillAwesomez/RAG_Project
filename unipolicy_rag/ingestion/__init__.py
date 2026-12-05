"""Ingestion: collect policy pages, load them, and split into shared passages.

Flow: collector (URLs -> raw files + manifest) -> loader (files -> Documents)
-> chunker (Documents -> Passages used by both retrievers).
"""
