"""M4: multi-owner corroboration gate (Equation 11).

supp(d) = |{ o(d') : d' in C_q, o(d') != o(d), pi_{s(d')} >= pi_min, match(a(d), a(d')) }|,
gate(d) = 1[supp(d) >= k - 1], match = token F1 >= 0.5 between extracted answer spans.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Sequence

from ..utils.text import token_f1


def gates(answers: Sequence[str], owners: Sequence[str], source_pi: Sequence[float], k: int,
          pi_min: float = 1.0, f1_threshold: float = 0.5,
          match: Callable[[str, str], float] = token_f1) -> List[int]:
    n = len(answers)
    out = []
    for i in range(n):
        if k <= 1:
            out.append(1)
            continue
        support = set()
        for j in range(n):
            if j == i or owners[j] == owners[i] or source_pi[j] < pi_min:
                continue
            if answers[i] and answers[j] and match(answers[i], answers[j]) >= f1_threshold:
                support.add(owners[j])
        out.append(1 if len(support) >= k - 1 else 0)
    return out
