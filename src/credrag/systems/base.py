"""Common interface. The runner calls, per query: sample -> world.candidates -> select -> generate -> feedback."""
from __future__ import annotations

from typing import List

from ..llm.prompt import build_prompt
from ..types import Candidate, Passage, Question


class System:
    name = "base"
    uses_trust = False

    def __init__(self, world, cfg: dict, rng, llm=None, extractor=None, chain=None):
        self.world, self.cfg, self.rng, self.llm, self.extractor, self.chain = world, cfg, rng, llm, extractor, chain
        self.n_sample = cfg.get("sources_per_query", 5)     # N
        self.k = cfg.get("docs_to_llm", 2)                   # K
        for name in world.order:
            self.on_register(world.sources[name], 0)

    # registry / ingestion hooks
    def on_register(self, source, t: int) -> None: pass
    def on_anchor(self, source, t: int) -> None: pass
    def admit(self, source, passages: List[Passage], t: int, world) -> List[Passage]: return list(passages)
    def revoked(self) -> set: return set()

    # query path
    def sample(self, t: int) -> List[str]:
        """N draws with replacement, uniform over active sources (dRAG overrides with usefulness weights)."""
        active = [s for s in self.world.order if s not in self.revoked()]
        return [active[i] for i in self.rng.integers(0, len(active), size=self.n_sample)]

    def select(self, q: Question, cands: List[Candidate], t: int) -> List[Candidate]:
        return sorted(cands, key=lambda c: -c.rel)[: self.k]

    def generate(self, q: Question, selected: List[Candidate]) -> str:
        return self.llm.generate([build_prompt(q.text, [c.passage.text for c in selected])])[0]

    def feedback(self, q: Question, y: str, selected: List[Candidate], correct: bool, t: int) -> None: pass

    def end_of_step(self, t: int) -> None: pass
    def finalize(self, t: int) -> None: pass

    # logging
    def trust_of(self, source: str) -> float: return float("nan")
