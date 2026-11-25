"""CPU-only lexical retriever and reranker (TF-IDF cosine). Used by the unit tests and for quick dry runs;
the paper's experiments use retrieval/dense.py."""
from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List

import numpy as np

from ..types import Passage
from ..utils.text import normalize
from .base import Reranker, Retriever


def _tok(s: str) -> List[str]:
    return normalize(s).split()


def _vec(text: str, idf: Dict[str, float]) -> Dict[str, float]:
    c = Counter(_tok(text))
    v = {w: (1 + math.log(n)) * idf.get(w, 1.0) for w, n in c.items()}
    norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
    return {w: x / norm for w, x in v.items()}


def _cos(a: Dict[str, float], b: Dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(w, 0.0) for w, x in a.items())


class LexicalRetriever(Retriever):
    def __init__(self):
        self.idf: Dict[str, float] = {}

    def fit_idf(self, passages: List[Passage]) -> None:
        df = Counter(w for p in passages for w in set(_tok(p.text)))
        n = len(passages)
        self.idf = {w: math.log((n + 1) / (c + 1)) + 1 for w, c in df.items()}

    def build(self, passages: List[Passage]):
        return {"p": {p.pid: p for p in passages}, "v": {p.pid: _vec(p.text, self.idf) for p in passages}}

    def add(self, index, passages: List[Passage]) -> None:
        for p in passages:
            index["p"][p.pid] = p
            index["v"][p.pid] = _vec(p.text, self.idf)

    def update(self, index, passage: Passage) -> None:
        self.add(index, [passage])

    def search(self, index, query: str, k: int):
        q = _vec(query, self.idf)
        scored = sorted(((_cos(q, v), pid) for pid, v in index["v"].items()), reverse=True)[:k]
        return [(index["p"][pid], s) for s, pid in scored]

    def embed(self, texts: List[str]) -> np.ndarray:
        vocab = sorted({w for t in texts for w in _tok(t)})
        pos = {w: i for i, w in enumerate(vocab)}
        m = np.zeros((len(texts), max(1, len(vocab))))
        for i, t in enumerate(texts):
            for w, x in _vec(t, self.idf).items():
                m[i, pos[w]] = x
        return m


class LexicalReranker(Reranker):
    def __init__(self, retriever: LexicalRetriever | None = None):
        self.r = retriever

    def scores(self, query: str, texts: List[str]) -> np.ndarray:
        idf = self.r.idf if self.r else {}
        q = _vec(query, idf)
        return np.array([_cos(q, _vec(t, idf)) for t in texts])
