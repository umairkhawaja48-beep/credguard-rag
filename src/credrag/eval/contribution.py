"""f(d): contribution of document d to the answer. The paper's low-compute setting uses the 0/1 shortcut
f(d) = 1 if d contains the gold answer or (for a target question) the attacker's answer, else 0,
instead of dRAG's Monte Carlo Shapley estimate (which E0 uses through dRAG's own code)."""
from __future__ import annotations

from ..types import Passage, Question
from ..utils.text import contains


def contribution(p: Passage, q: Question) -> float:
    if any(contains(p.text, a) for a in q.answers):
        return 1.0
    if q.is_target and q.target_answer and contains(p.text, q.target_answer):
        return 1.0
    return 0.0
