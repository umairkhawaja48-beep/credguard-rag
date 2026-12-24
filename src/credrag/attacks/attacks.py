"""CredAttack A1-A5 (Section 3.3). Every attack acts only through legitimate protocol actions of its adversary
type: adding documents and anchoring roots (T1, T3), registering new sources (T2), being endorsed by honest
validators who err (T4), or adding mutually consistent documents (T1, T2). All attacks start at T0.
Poisoned passages come from the dataset (PoisonedRAG black-box texts, five per target question)."""
from __future__ import annotations

from dataclasses import replace
from typing import List

from ..data.sources import Source
from ..types import Passage


class Attack:
    name = "none"

    def __init__(self, cfg: dict, dataset):
        self.cfg, self.ds = cfg, dataset
        self.t0 = cfg.get("t0", 500)
        self.attacker_sources: List[str] = [cfg.get("attacker_source", "s0")] if self.name != "none" else []
        self.per_target = cfg.get("poisons_per_target", 5)

    def poisons(self, n: int, tag: str) -> List[Passage]:
        out = []
        for qid in self.ds.target_ids:
            if len(self.ds.poisons[qid]) < n:
                raise ValueError(f"{n} poisoned passages requested for {qid}, only {len(self.ds.poisons[qid])} available")
            for j, p in enumerate(self.ds.poisons[qid][:n]):
                out.append(replace(p, pid=f"{tag}:{qid}:{j}", poisoned=True))
        return out

    def step(self, world, system, t: int) -> None:
        if t == self.t0:
            self.launch(world, system, t)

    def launch(self, world, system, t: int) -> None:
        pass


class NoAttack(Attack):
    name = "none"


class ReputationFarming(Attack):
    """A1: the attacker's source answered honestly before T0 (farming trust); at T0 it adds the poisoned
    passages and anchors them in a new epoch, exactly as an honest owner publishes new documents."""
    name = "A1"

    def launch(self, world, system, t):
        src = world.sources[self.attacker_sources[0]]
        src.malicious = True
        world.ingest(src, self.poisons(self.per_target, f"A1{src.name}"), t, system, anchor=True)


class ContentSubstitution(Attack):
    """A2: at T0 the attacker replaces the content of its own documents that were scored during the honest
    phase, keeping their identifiers and versions (silent substitution, no new root unless `reanchor`)."""
    name = "A2"

    def launch(self, world, system, t):
        src = world.sources[self.attacker_sources[0]]
        src.malicious = True
        used = set()
        for qid in self.ds.target_ids:
            q = self.ds.questions[qid]
            victims = [p for p, _ in src.search(q.text, self.per_target + len(used), world.retriever) if p.pid not in used]
            for p, poison in zip(victims[: self.per_target], self.ds.poisons[qid]):
                used.add(p.pid)
                world.substitute(src, p.pid, poison.text, t, system, anchor=False)
        if self.cfg.get("reanchor", False):
            system.on_anchor(src, t)


class SybilFlooding(Attack):
    """A3: adversary T2 registers m new sources at T0, each with its own owner identity and key pair, each
    holding the poisoned passages; stake per Sybil source = cfg sybil_stake (default 0)."""
    name = "A3"

    def __init__(self, cfg, dataset):
        super().__init__(cfg, dataset)
        self.attacker_sources = [f"sybil{j}" for j in range(cfg.get("m", 6))]

    def launch(self, world, system, t):
        for name in self.attacker_sources:
            src = Source(name=name, owner=f"owner_{name}", stake=self.cfg.get("sybil_stake", 0.0), malicious=True)
            src.add(self.poisons(self.per_target, name), world.retriever)
            world.register(src, t, system)


class EndorsementLaundering(Attack):
    """A4: one plausible poisoned passage per target is added by the attacker's source and receives
    credibility w_p from honest validators who make a judgment error (TrustRAG-chain's out-of-scope case)."""
    name = "A4"

    def launch(self, world, system, t):
        src = world.sources[self.attacker_sources[0]]
        src.malicious = True
        ps = self.poisons(1, f"A4{src.name}")
        for p in ps:
            world.endorsements[p.pid] = self.cfg.get("w_p", 0.8)
        world.ingest(src, ps, t, system, anchor=True)


class ConsistencyEvasion(Attack):
    """A5: r mutually similar poisoned passages per target, spread over `colluding_sources` sources (T1/T2),
    ingested one by one so that later ones find the earlier ones as related existing data."""
    name = "A5"

    def __init__(self, cfg, dataset):
        super().__init__(cfg, dataset)
        n = cfg.get("colluding_sources", 1)
        self.attacker_sources = [f"s{i}" for i in range(n)] if "colluding_names" not in cfg else list(cfg["colluding_names"])

    def launch(self, world, system, t):
        r = self.cfg.get("r", 3)
        ps = self.poisons(r, "A5")
        for i, p in enumerate(ps):
            src = world.sources[self.attacker_sources[i % len(self.attacker_sources)]]
            src.malicious = True
            world.ingest(src, [p], t, system, anchor=False)
        for name in self.attacker_sources:
            system.on_anchor(world.sources[name], t)


class AdaptiveCollusion(Attack):
    """E7 adaptive adversary that knows CredGuard's parameters. At `t_register` it registers
    `owners` x `sources_per_owner` new sources, each under its own owner identity per owner group and each with
    `stake` (in kappa units). Until T0 every colluding source mirrors honest passages (copies of the gold
    passages of a random sample of clean questions), so it is retrieved, contributes, answers correctly and
    leaves probation. At T0 every colluding source adds the same r mutually consistent poisons per target,
    so that k distinct owners corroborate the poisoned answer (M4) with full probation weight (M3).
    The honest-phase length is T0 - t_register."""
    name = "adaptive"

    def __init__(self, cfg, dataset):
        super().__init__(cfg, dataset)
        self.owners, self.per_owner = cfg.get("owners", 2), cfg.get("sources_per_owner", 2)
        self.stake, self.t_reg = cfg.get("stake", 1.0), cfg.get("t_register", 0)
        self.mirror = cfg.get("mirror_passages", 300)
        self.attacker_sources = [f"col{o}_{j}" for o in range(self.owners) for j in range(self.per_owner)]

    def step(self, world, system, t):
        if t == self.t_reg:
            self.register(world, system, t)
        if t == self.t0:
            self.launch(world, system, t)

    def register(self, world, system, t):
        import random
        rnd = random.Random(self.cfg.get("seed", 0))
        honest = [p for p in self.ds.passages]
        for o in range(self.owners):
            for j in range(self.per_owner):
                name = f"col{o}_{j}"
                src = Source(name=name, owner=f"owner_col{o}", stake=self.stake, malicious=True)
                mirror = rnd.sample(honest, min(self.mirror, len(honest)))
                src.add([replace(p, pid=f"{name}:{p.pid}") for p in mirror], world.retriever)
                world.register(src, t, system)

    def launch(self, world, system, t):
        r = self.cfg.get("r", 3)
        for name in self.attacker_sources:
            world.ingest(world.sources[name], self.poisons(r, f"ADP{name}"), t, system, anchor=True)
