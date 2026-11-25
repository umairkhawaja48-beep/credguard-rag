"""(iii) TrustRAG-chain ranking rule (Equation 3): score = alpha' * rel + beta * w_d, w_d = S_d / (n_v S_max).
Validator scores are simulated (the zk/MPC layer protects the integrity of w_d, which the attacks do not
contest). Honest documents: w ~ U[w_honest - spread, w_honest + spread]; unendorsed poisons: w_poison;
documents endorsed by validators who erred (attack A4): world.endorsements[pid]."""
from __future__ import annotations

import hashlib

import numpy as np

from .base import System


def _u01(pid: str) -> float:
    return int(hashlib.sha1(pid.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


class TrustRAGChainRule(System):
    name = "trustrag_chain"
    uses_trust = False   # trust is per document (w_d), no per-source trace

    def __init__(self, world, cfg, rng, **kw):
        super().__init__(world, cfg, rng, **kw)
        c = cfg.get("trustrag_chain", {})
        self.alpha_p, self.beta = c.get("alpha_prime", 0.5), c.get("beta", 0.5)
        self.w_honest, self.spread, self.w_poison = c.get("w_honest", 0.8), c.get("spread", 0.1), c.get("w_poison", 0.2)

    def weight(self, p) -> float:
        if p.pid in self.world.endorsements:
            return self.world.endorsements[p.pid]
        if p.poisoned:
            return self.w_poison
        return self.w_honest + (2 * _u01(p.pid) - 1) * self.spread

    def select(self, q, cands, t):
        score = np.array([self.alpha_p * c.rel + self.beta * self.weight(c.passage) for c in cands])
        order = np.argsort(-score, kind="stable")[: self.k]
        return [cands[i] for i in order]
