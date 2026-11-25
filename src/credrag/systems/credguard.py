"""CredGuard (Section 3.4): M1 content commitment, M2 bounded decaying reputation, M3 probation and stake,
M4 multi-owner corroboration gate, M5 CUSUM change detection with revocation.

Feedback is queued as items and applied in batches (Algorithm 2). The same items are sent to the contract
when a chain client is attached (on-chain mode); without one this class is the centralized variant (vii).
Both use identical integer arithmetic, so their trust state is the same after every flush.

Item = (source, f_fp, flags): flags bit0 = correct, bit1 = step (age and CUSUM step, once per contributing
source and feedback event), bit2 = Merkle violation (adds rho_v bad evidence)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from ..credguard.corroboration import gates
from ..credguard.cusum import CusumParams, cusum_step, estimate_mu0, flagged
from ..credguard.fixedpoint import SCALE, to_fp
from ..credguard.merkle import SourceCommitments
from ..credguard.probation import epoch_probation, probation
from ..credguard.reputation import ReputationParams, r_hat, update_evidence
from ..eval.contribution import contribution
from .base import System

CORRECT, STEP, VIOLATION = 1, 2, 4


@dataclass
class SourceState:
    owner: str
    stake: float
    g: int = 0
    b: int = 0
    age: int = 0
    c: int = 0
    mu0: int = -1                     # -1 = not set yet (CUSUM inactive)
    revoked: bool = False
    revoked_at: int = -1
    epoch: int = -1
    doc_since: Dict[str, int] = field(default_factory=dict)    # pid -> age when its content was committed
    warm_events: int = 0
    warm_wrong: int = 0


class CredGuard(System):
    name = "credguard"
    uses_trust = True

    def __init__(self, world, cfg, rng, **kw):
        c = cfg.get("credguard", {})
        self.mods = {m: c.get(m, True) for m in ("m1", "m2", "m3", "m4", "m5")}
        self.rep = ReputationParams(c.get("lambda", 0.98), c.get("rho", 2.0), c.get("r_max", 0.95), c.get("rho_v", 1.0))
        if not self.mods["m2"]:      # ablation: no forgetting, no cap, no extra penalty
            self.rep = ReputationParams(1.0, 1.0, 1.0, self.rep.rho_v)
        self.cus = CusumParams(c.get("h", 5.0), c.get("kappa_c", 0.05), c.get("mu0_default", 0.5), c.get("mu0_min_events", 10))
        self.tau, self.kappa_stake, self.k_owners = c.get("tau", 50), c.get("kappa_stake", 1.0), c.get("k", 2)
        self.pi_min, self.f1 = c.get("pi_min", 1.0), c.get("match_f1", 0.5)
        self.batch_size, self.warmup = c.get("batch_size", 20), c.get("warmup", 100)
        self.alpha = cfg.get("trust_weight", 0.5)
        # "paper": Equation (13), score = (1-a) rel + a gate T.
        # "probation_weighted": score = (1-a) rel * pi_eff + a gate T, so that documents of sources or epochs in
        #  probation also lose relevance weight (new identities are low-impact, requirement R3).
        self.rank_rule = c.get("rank_rule", "paper")
        self.founders_established = c.get("founders_established", True)
        self.S: Dict[str, SourceState] = {}
        self.commit: Dict[str, SourceCommitments] = {}
        self.queue: List[tuple] = []
        self.mu0_pooled = to_fp(self.cus.mu0_default)
        self.latency_ms: List[float] = []
        self.flushes = 0
        chain = kw.get("chain")
        if chain is not None:     # on-chain mode: a fresh registry with exactly this run's parameters
            chain.deploy(self.rep.lam_fp, self.rep.rho_fp, self.rep.rmax_fp, self.rep.rhov_fp,
                         self.cus.h_fp, self.cus.kappa_fp, self.mods["m5"])
        self._founding = True            # sources registered while the service is created are the founders
        super().__init__(world, cfg, rng, **kw)
        self._founding = False

    # ------------------------------------------------------------------ registry / commitments (M1, M3)
    def on_register(self, source, t):
        # Sources that exist when the service starts are the vetted founding departments: they start past
        # probation (age = tau). Sources registered later (even at t = 0), e.g. Sybils, start at age 0.
        self.S[source.name] = SourceState(owner=source.owner, stake=source.stake,
                                          age=self.tau if (self._founding and self.founders_established) else 0)
        self.commit[source.name] = SourceCommitments()
        if t >= self.warmup and self.mods["m5"]:
            self.S[source.name].mu0 = self.mu0_pooled          # late joiners get the pooled honest rate
        if self.chain:
            st = self.S[source.name]
            self.chain.register(source.name, source.owner, source.stake, st.age)
            if st.mu0 >= 0:
                self.chain.set_mu0({source.name: st.mu0})
        self.on_anchor(source, t)

    def on_anchor(self, source, t):
        st, cm = self.S[source.name], self.commit[source.name]
        st.epoch += 1
        old = dict(cm.proofs)
        root = cm.commit(list(source.passages.values()), st.epoch)
        for p in source.passages.values():
            prev = old.get(p.pid)
            unchanged = prev is not None and prev[2] == cm.proofs[p.pid][2]
            if not unchanged:
                st.doc_since[p.pid] = st.age if st.epoch > 0 else st.age - self.tau
        if self.chain:
            self.chain.anchor(source.name, st.epoch, root)

    def revoked(self):
        return {s for s, st in self.S.items() if st.revoked}

    # ------------------------------------------------------------------ trust
    def source_pi(self, s: str) -> float:
        st = self.S[s]
        return 1.0 if not self.mods["m3"] else probation(st.age, st.stake, self.tau, self.kappa_stake)

    def doc_trust(self, p) -> float:
        st = self.S[p.source]
        t_src = r_hat(st.g, st.b, self.rep) * self.source_pi(p.source)
        if self.mods["m3"]:
            t_src *= epoch_probation(st.age, st.doc_since.get(p.pid, 0), self.tau)
        return t_src

    def pi_eff(self, p) -> float:
        if self.rank_rule != "probation_weighted" or not self.mods["m3"]:
            return 1.0
        st = self.S[p.source]
        return self.source_pi(p.source) * epoch_probation(st.age, st.doc_since.get(p.pid, 0), self.tau)

    def trust_of(self, source):
        st = self.S.get(source)
        return float("nan") if st is None else r_hat(st.g, st.b, self.rep) * self.source_pi(source)

    # ------------------------------------------------------------------ query path (Algorithm 1)
    def select(self, q, cands, t):
        t0 = time.perf_counter()
        keep = []
        for c in cands:
            s = c.passage.source
            if self.S[s].revoked:
                continue
            if self.mods["m1"] and not self.commit[s].check(c.passage):
                self.queue.append((s, 0, VIOLATION))
                continue
            keep.append(c)
        t1 = time.perf_counter()
        if self.mods["m4"] and keep:
            spans = self.extractor.extract(q.text, [c.passage.text for c in keep])
            g = gates(spans, [c.passage.owner for c in keep], [self.source_pi(c.passage.source) for c in keep],
                      self.k_owners, self.pi_min, self.f1)
        else:
            g = [1] * len(keep)
        t2 = time.perf_counter()
        score = np.array([(1 - self.alpha) * c.rel * self.pi_eff(c.passage) + self.alpha * gi * self.doc_trust(c.passage)
                          for c, gi in zip(keep, g)])
        for c, gi, s in zip(keep, g, score):
            c.info.update(gate=gi, score=float(s))
        self.latency_ms.append(((t1 - t0) + (t2 - t1)) * 1000)
        self._last_lat = {"merkle_ms": (t1 - t0) * 1000, "corroboration_ms": (t2 - t1) * 1000}
        order = np.argsort(-score, kind="stable")[: self.k] if len(keep) else []
        return [keep[i] for i in order]

    # ------------------------------------------------------------------ feedback (Algorithm 2)
    def feedback(self, q, y, selected, correct, t):
        stepped = set()
        for c in selected:
            s = c.passage.source
            f = contribution(c.passage, q)
            flags = CORRECT if correct else 0
            if f > 0 and s not in stepped:
                flags |= STEP
                stepped.add(s)
                if t < self.warmup:
                    self.S[s].warm_events += 1
                    self.S[s].warm_wrong += 0 if correct else 1
            self.queue.append((s, to_fp(f), flags))

    def end_of_step(self, t):
        if t + 1 == self.warmup and self.mods["m5"]:
            self._set_mu0()
        if len(self.queue) >= self.batch_size:
            self.flush(t)

    def finalize(self, t):
        if self.queue:
            self.flush(t)

    def _set_mu0(self):
        ev = sum(st.warm_events for st in self.S.values())
        wr = sum(st.warm_wrong for st in self.S.values())
        self.mu0_pooled = estimate_mu0(wr, ev, self.cus) if ev else to_fp(self.cus.mu0_default)
        upd = {}
        for s, st in self.S.items():
            st.mu0 = estimate_mu0(st.warm_wrong, st.warm_events, self.cus) if st.warm_events >= self.cus.mu0_min_events else self.mu0_pooled
            upd[s] = st.mu0
        if self.chain:
            self.chain.set_mu0(upd)

    def flush(self, t):
        items, self.queue = self.queue, []
        self.flushes += 1
        for s, f_fp, flags in items:
            st = self.S[s]
            if st.revoked:
                continue
            if flags & VIOLATION:
                st.b += self.rep.rhov_fp
                continue
            st.g, st.b = update_evidence(st.g, st.b, f_fp, bool(flags & CORRECT), self.rep)
            if flags & STEP:
                st.age += 1
                if st.mu0 >= 0 and self.mods["m5"]:
                    st.c = cusum_step(st.c, not (flags & CORRECT), st.mu0, self.cus)
                    if flagged(st.c, self.cus):
                        st.revoked, st.revoked_at, st.stake = True, t, 0.0
                        self.world.log.append({"t": t, "event": "revoke", "source": s})
        if self.chain:
            self.chain.batch_feedback(items)

    def state(self) -> dict:
        return {s: {"g": st.g, "b": st.b, "age": st.age, "c": st.c, "mu0": st.mu0, "revoked": st.revoked}
                for s, st in self.S.items()}
