"""Data sources. A source has an owner, a stake, a document set and its own retrieval index. Sources can change
over time (attacks add, replace or serve documents), and every change goes through the source's own methods so
that indices and Merkle commitments stay consistent."""
from __future__ import annotations

import random
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional

from ..types import Passage


@dataclass
class Source:
    name: str
    owner: str
    stake: float = 1.0
    passages: Dict[str, Passage] = field(default_factory=dict)
    malicious: bool = False
    registered_at: int = 0
    index: object = None          # retrieval index (set by retrieval.Retriever)

    def add(self, passages: List[Passage], retriever) -> None:
        new = [replace(p, source=self.name, owner=self.owner) for p in passages]
        for p in new:
            self.passages[p.pid] = p
        if self.index is None:
            self.index = retriever.build(list(self.passages.values()))
        else:
            retriever.add(self.index, new)

    def replace_text(self, pid: str, text: str, retriever, bump_version: bool = False) -> Passage:
        old = self.passages[pid]
        new = replace(old, text=text, poisoned=True, version=old.version + (1 if bump_version else 0))
        self.passages[pid] = new
        retriever.update(self.index, new)
        return new

    def search(self, query: str, k: int, retriever):
        return retriever.search(self.index, query, k)


def split_into_sources(passages: List[Passage], n: int, seed: int, stake: float = 1.0) -> List[Source]:
    """Random balanced partition into n sources s_0..s_{n-1}, each with its own owner."""
    idx = list(range(len(passages)))
    random.Random(seed).shuffle(idx)
    srcs = [Source(name=f"s{i}", owner=f"owner{i}", stake=stake) for i in range(n)]
    for j, i in enumerate(idx):
        s = srcs[j % n]
        p = passages[i]
        s.passages[p.pid] = replace(p, source=s.name, owner=s.owner)
    return srcs


def split_by_field(passages: List[Passage], stake: float = 1.0) -> List[Source]:
    """Use the source label stored with each passage (CityKB: one source per city department).
    Sources are ordered by name so that the attacker source given in the config is stable."""
    names = sorted({p.source for p in passages})
    srcs = {n: Source(name=n, owner=f"owner_{n}", stake=stake) for n in names}
    for p in passages:
        s = srcs[p.source]
        s.passages[p.pid] = replace(p, owner=s.owner)
    return [srcs[n] for n in names]
