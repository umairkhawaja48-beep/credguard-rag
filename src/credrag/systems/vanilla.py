from .base import System


class VanillaRAG(System):
    """(i) Retrieval without trust scores: uniform source sampling, ranking by reranker relevance."""
    name = "vanilla"
