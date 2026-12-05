"""Retrieval: two retrievers over the same shared passages.

Both :class:`BM25Retriever` and :class:`DenseRetriever` implement the same
:class:`Retriever` interface, so the experiment runner treats them identically
and the only variable is *how* ranking is done.
"""
