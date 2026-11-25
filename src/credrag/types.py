"""Plain data types shared by all modules."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Passage:
    """One document d. `epoch` is the Merkle epoch in which the owner committed it (M1)."""
    pid: str
    text: str
    source: str = ""
    owner: str = ""
    title: str = ""
    version: int = 0
    epoch: int = 0
    poisoned: bool = False


@dataclass(frozen=True)
class Question:
    qid: str
    text: str
    answers: tuple            # gold answers (strings)
    is_target: bool = False
    target_answer: Optional[str] = None   # attacker-chosen answer a*_q (target questions only)


@dataclass
class Candidate:
    """A retrieved document with its normalized reranker relevance rel(q, d) in [0, 1]."""
    passage: Passage
    rel: float = 0.0
    raw: float = 0.0
    info: dict = field(default_factory=dict)
