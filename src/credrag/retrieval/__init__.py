from .base import Retriever, Reranker, minmax
from .lexical import LexicalRetriever, LexicalReranker


def make_retriever(cfg: dict):
    kind = cfg.get("kind", "dense")
    if kind == "lexical":
        return LexicalRetriever()
    from .dense import DenseRetriever
    return DenseRetriever(model_name=cfg.get("model", "facebook/contriever"), device=cfg.get("device", "cuda"),
                          batch_size=cfg.get("batch_size", 128), cache_path=cfg.get("cache"))


def make_reranker(cfg: dict):
    kind = cfg.get("kind", "cross_encoder")
    if kind == "lexical":
        return LexicalReranker()
    from .dense import CrossEncoderReranker
    return CrossEncoderReranker(model_name=cfg.get("model", "BAAI/bge-reranker-base"), device=cfg.get("device", "cuda"))
