"""(iv) DeRAG-style ingestion gate: a new document d is accepted iff V(d) * V_sem(d) >= theta, where
V_sem(d) = 1 if the mean cosine similarity between d and the related existing data exceeds tau_sem.
Documents are ingested one by one, so already accepted colluding passages count as existing data (attack A5).
V(d), the validators' weighted score, is simulated with a constant for plausible documents (cfg).
tau_sem = "auto" sets the threshold so that `calib_accept` (95%) of honest documents of the initial corpus pass."""
from __future__ import annotations

from .base import System


class DeRAGGate(System):
    name = "derag_gate"

    def __init__(self, world, cfg, rng, **kw):
        super().__init__(world, cfg, rng, **kw)
        c = cfg.get("derag", {})
        self.theta, self.tau, self.related_k, self.v = c.get("theta", 0.5), c.get("tau_sem", 0.5), c.get("related_k", 5), c.get("validator_score", 0.8)
        self.rejected = 0
        if self.tau == "auto":   # accept `calib_accept` of honest documents (calibrated on the initial corpus)
            self.tau = self._calibrate(c.get("calib_n", 200), c.get("calib_accept", 0.95))

    def _calibrate(self, n, accept):
        import numpy as np
        pool = [p for name in self.world.order for p in self.world.sources[name].passages.values()]
        idx = np.random.default_rng(12345).choice(len(pool), size=min(n, len(pool)), replace=False)   # own RNG: keeps the run's sampling identical to the other systems
        sims = []
        for i in idx:
            p = pool[int(i)]
            rel = self.world.related_existing(p.text, self.related_k, exclude_pids=[p.pid])
            if rel:
                sims.append(float(self.world.cosine(p.text, [r.text for r in rel]).mean()))
        return float(np.quantile(sims, 1 - accept)) if sims else 0.5

    def admit(self, source, passages, t, world):
        accepted = []
        for p in passages:
            related = world.related_existing(p.text, self.related_k, exclude_pids=[p.pid])
            pool = [r.text for r in related] + [a.text for a in accepted][-self.related_k:]
            sim = float(world.cosine(p.text, pool).mean()) if pool else 0.0
            v_sem = 1.0 if sim > self.tau else 0.0
            if self.v * v_sem >= self.theta:
                accepted.append(p)
            else:
                self.rejected += 1
        return accepted
