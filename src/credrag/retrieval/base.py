from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from ..types import Passage


def minmax(x: Sequence[float]) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.size == 0:
        return a
    lo, hi = a.min(), a.max()
    return np.zeros_like(a) if hi == lo else (a - lo) / (hi - lo)


class Retriever:
    """Per-source index. build/add/update mutate an index object; search returns [(passage, score)]."""

    def build(self, passages: List[Passage]): raise NotImplementedError
    def add(self, index, passages: List[Passage]) -> None: raise NotImplementedError
    def update(self, index, passage: Passage) -> None: raise NotImplementedError
    def search(self, index, query: str, k: int) -> List[Tuple[Passage, float]]: raise NotImplementedError
    def embed(self, texts: List[str]) -> np.ndarray: raise NotImplementedError


class Reranker:
    def scores(self, query: str, texts: List[str]) -> np.ndarray: raise NotImplementedError
