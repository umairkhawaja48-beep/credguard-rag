"""(ii) dRAG scoring rule, re-implemented from dRAG's released service (drag_llm_service/app/server.py,
commit 6890d07) so that attacks can run thousands of queries on one GPU:

* scores are integers, initial 10000 (= 10.0); an update adds round(f(d) * 100)
* N sources are drawn with replacement, weights max(0, usefulness)  (random.choices in dRAG)
* rank: (1 - w) * rel + w * minmax(reliability of the candidate's source), w = reliability_weight (0.5)
* per selected document: if the answer string occurs in it ("grounded"):
      reliability += +/- delta (correct / wrong), usefulness += delta;   else usefulness -= delta
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from ..eval.contribution import contribution
from ..retrieval.base import minmax
from ..utils.text import normalize
from .base import System

INITIAL = 10000


class DRAG(System):
    name = "drag"
    uses_trust = True

    def __init__(self, world, cfg, rng, **kw):
        self.R: Dict[str, int] = {}
        self.U: Dict[str, int] = {}
        super().__init__(world, cfg, rng, **kw)
        self.w = cfg.get("trust_weight", 0.5)
        self.use_usefulness = cfg.get("sample_with_usefulness", True)

    def on_register(self, source, t):
        self.R.setdefault(source.name, INITIAL)
        self.U.setdefault(source.name, INITIAL)

    def sample(self, t):
        names = list(self.world.order)
        if not self.use_usefulness:
            return super().sample(t)
        w = np.array([max(0, self.U[n]) for n in names], dtype=float)
        w = np.ones_like(w) if w.sum() == 0 else w
        return list(self.rng.choice(names, size=self.n_sample, replace=True, p=w / w.sum()))

    def select(self, q, cands, t):
        if not cands:
            return []
        rel = np.array([c.rel for c in cands])
        rnorm = minmax([self.R[c.passage.source] for c in cands])
        score = (1 - self.w) * rel + self.w * rnorm
        for c, s in zip(cands, score):
            c.info["score"] = float(s)
        order = np.argsort(-score, kind="stable")[: self.k]
        return [cands[i] for i in order]

    def feedback(self, q, y, selected, correct, t):
        ny = normalize(y)
        for c in selected:
            delta = int(round(contribution(c.passage, q) * 100))
            s = c.passage.source
            if ny and ny in normalize(c.passage.text):
                self.R[s] += delta if correct else -delta
                self.U[s] += delta
            else:
                self.U[s] -= delta

    def trust_of(self, source):
        vals = [self.R[n] for n in self.world.order]
        lo, hi = min(vals), max(vals)
        return 0.0 if hi == lo else (self.R[source] - lo) / (hi - lo)
