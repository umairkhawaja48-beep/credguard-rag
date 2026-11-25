"""The simulated multi-source RAG environment: sources, retrieval, reranking, ingestion and substitution.
Every system sees the same World API; attacks change the world only through these methods."""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from .data.sources import Source
from .retrieval.base import minmax
from .types import Candidate, Passage, Question


class World:
    def __init__(self, sources: List[Source], retriever, reranker, docs_per_source: int = 3):
        self.order: List[str] = [s.name for s in sources]
        self.sources: Dict[str, Source] = {s.name: s for s in sources}
        self.retriever, self.reranker, self.m = retriever, reranker, docs_per_source
        self.endorsements: Dict[str, float] = {}   # pid -> validator credibility w_p (attack A4)
        self.log: List[dict] = []

    # ---- retrieval -------------------------------------------------------------------------------
    def candidates(self, q: Question, sampled: List[str], exclude=()) -> List[Candidate]:
        """dRAG-style: query each *distinct* sampled source (in registry order) for M documents, then score all
        candidates with the reranker and min-max normalize to rel(q, d) in [0, 1]."""
        chosen = set(sampled) - set(exclude)
        cands: List[Candidate] = []
        for name in self.order:
            if name in chosen:
                for p, s in self.sources[name].search(q.text, self.m, self.retriever):
                    cands.append(Candidate(passage=p, raw=s))
        if cands:
            sc = self.reranker.scores(q.text, [c.passage.text for c in cands])
            for c, r, raw in zip(cands, minmax(sc), sc):
                c.rel, c.info["rerank"] = float(r), float(raw)
        return cands

    # ---- changes made by data owners (honest or not) -----------------------------------------------
    def register(self, source: Source, t: int, system) -> None:
        source.registered_at = t
        self.sources[source.name] = source
        self.order.append(source.name)
        if source.index is None:
            source.index = self.retriever.build(list(source.passages.values()))
        system.on_register(source, t)
        self.log.append({"t": t, "event": "register", "source": source.name, "owner": source.owner})

    def ingest(self, source: Source, passages: List[Passage], t: int, system, anchor: bool = True) -> List[Passage]:
        accepted = system.admit(source, passages, t, self)
        if accepted:
            source.add(accepted, self.retriever)
            if anchor:
                system.on_anchor(source, t)
        self.log.append({"t": t, "event": "ingest", "source": source.name, "n": len(passages), "accepted": len(accepted)})
        return accepted

    def substitute(self, source: Source, pid: str, text: str, t: int, system, anchor: bool = False) -> None:
        source.replace_text(pid, text, self.retriever)
        if anchor:
            system.on_anchor(source, t)
        self.log.append({"t": t, "event": "substitute", "source": source.name, "pid": pid, "anchored": anchor})

    def related_existing(self, text: str, k: int, exclude_pids=()) -> List[Passage]:
        hits = []
        for name in self.order:
            hits += self.sources[name].search(text, k + len(exclude_pids), self.retriever)
        hits = [(p, s) for p, s in hits if p.pid not in set(exclude_pids)]
        hits.sort(key=lambda x: -x[1])
        return [p for p, _ in hits[:k]]

    def cosine(self, a: str, others: List[str]) -> np.ndarray:
        m = self.retriever.embed([a] + list(others))
        m = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12)
        return m[1:] @ m[0]
