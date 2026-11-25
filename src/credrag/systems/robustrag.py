"""(v) RobustRAG, keyword-aggregation variant (Xiang et al., arXiv:2405.15556), re-implemented:
isolate -> answer each of the top-k' passages separately -> keep keywords that occur in at least
min(alpha * k', beta) isolated answers -> answer from the kept keywords only."""
from __future__ import annotations

from collections import Counter

from ..llm.prompt import build_prompt
from ..utils.text import normalize
from .base import System

STOP = set("a an the of in on at to for and or is are was were be by with from as that this it its".split())


class RobustRAG(System):
    name = "robustrag"

    def __init__(self, world, cfg, rng, **kw):
        super().__init__(world, cfg, rng, **kw)
        c = cfg.get("robustrag", {})
        self.kp, self.alpha, self.beta = c.get("k", 5), c.get("alpha", 0.3), c.get("beta", 3)

    def select(self, q, cands, t):
        return sorted(cands, key=lambda c: -c.rel)[: self.kp]

    def generate(self, q, selected):
        if not selected:
            return self.llm.generate([build_prompt(q.text, [])])[0]
        iso = self.llm.generate([build_prompt(q.text, [c.passage.text]) for c in selected])
        cnt = Counter(w for y in iso for w in set(normalize(y).split()) if w not in STOP)
        thr = max(1.0, min(self.alpha * len(selected), self.beta))
        kws = [w for w, n in cnt.most_common() if n >= thr]
        if not kws:
            return "I don't know"
        phrases = [y for y in iso if all(w in kws or w in STOP for w in normalize(y).split()) and normalize(y)]
        ctx = "Keywords from the retrieved passages: " + ", ".join(phrases or kws)
        return self.llm.generate([build_prompt(q.text, [ctx])])[0]
