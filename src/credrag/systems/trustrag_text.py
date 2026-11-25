"""(vi) TrustRAG (Zhou et al., arXiv:2501.00879), re-implemented in two stages:
1) K-means (k = 2) on the embeddings of the top-n candidates; inside each cluster, every document whose nearest
   neighbour has cosine > `cluster_sim` is treated as injected and removed (poisons are near-duplicates).
   If all top-n documents are removed, the model answers from internal knowledge (empty context);
2) internal-knowledge check: the LLM answers without context; if some remaining documents agree with that
   answer (token F1 >= 0.5 on extracted spans), only those are kept, otherwise all remaining are kept."""
from __future__ import annotations

import numpy as np

from ..llm.prompt import build_prompt
from ..utils.text import token_f1
from .base import System


def _two_means(x: np.ndarray, iters: int = 20, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = x[rng.choice(len(x), 2, replace=False)]
    lab = np.zeros(len(x), int)
    for _ in range(iters):
        lab = np.argmax(x @ c.T, axis=1)
        new = np.stack([x[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(2)])
        new /= np.linalg.norm(new, axis=1, keepdims=True) + 1e-12
        if np.allclose(new, c):
            break
        c = new
    return lab


class TrustRAGText(System):
    name = "trustrag_text"

    def __init__(self, world, cfg, rng, **kw):
        super().__init__(world, cfg, rng, **kw)
        c = cfg.get("trustrag_text", {})
        self.n, self.sim, self.stage2 = c.get("top_n", 5), c.get("cluster_sim", 0.88), c.get("stage2", True)
        self.removed = 0

    def select(self, q, cands, t):
        top = sorted(cands, key=lambda c: -c.rel)[: self.n]
        if len(top) >= 3:
            e = self.world.retriever.embed([c.passage.text for c in top])
            e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-12)
            lab = _two_means(e)
            drop = set()
            for j in (0, 1):
                idx = np.where(lab == j)[0]
                if len(idx) >= 2:
                    s = e[idx] @ e[idx].T
                    np.fill_diagonal(s, -1.0)
                    # near-duplicate filter inside the cluster (TrustRAG's ROUGE-style check): every
                    # document whose closest neighbour in the same cluster exceeds `cluster_sim` is removed
                    drop |= {int(idx[i]) for i in range(len(idx)) if s[i].max() > self.sim}
            if drop:
                # If every top-n document falls in a suspicious cluster, TrustRAG answers from the
                # model's internal knowledge only, i.e. with an empty context.
                self.removed += len(drop)
                top = [c for i, c in enumerate(top) if i not in drop]
        if not top:
            return []
        if self.stage2 and self.extractor is not None:
            y0 = self.llm.generate([build_prompt(q.text, [])])[0]
            spans = self.extractor.extract(q.text, [c.passage.text for c in top])
            agree = [c for c, a in zip(top, spans) if a and token_f1(a, y0) >= 0.5]
            if agree:
                top = agree
        return top[: self.k]
