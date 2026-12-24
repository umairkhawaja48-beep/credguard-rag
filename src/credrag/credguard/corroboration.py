"""M4: multi-owner corroboration gate (Equation 13).

supp(d) = |{ o(d') : d' in C_q, o(d') != o(d), pi_{s(d')} >= pi_min, match(a(d), a(d')) }|,
gate(d) = 1[supp(d) >= k - 1].

match(a, b) is true if the token F1 between the two extracted answer spans is at least 0.5 and both spans state the
same numbers. The second condition is needed for numerical facts: "14 days" and "21 days" have F1 = 0.5 and
"1 June 2024" and "1 June 2025" have F1 = 0.67, so token overlap alone would let an honest document corroborate a
poisoned value. Numbers are compared as values: numerals with currency symbols, percent signs and thousands
separators removed ("£1,200" = "1200"), and number words ("three" = "3").
"""
from __future__ import annotations

import re
from typing import Callable, List, Sequence

from ..utils.text import token_f1

_WORDS = {w: float(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split())}
_WORDS.update({"thirty": 30.0, "forty": 40.0, "fifty": 50.0, "sixty": 60.0, "seventy": 70.0, "eighty": 80.0,
               "ninety": 90.0, "hundred": 100.0})
_TOKEN = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?|[a-z]+")
_CURRENCY = re.compile(r"[£$€¥%]")


def numbers(span: str) -> List[float]:
    """Multiset of the numeric values stated in a span, as a sorted list."""
    out = []
    for tok in _TOKEN.findall((span or "").lower()):
        if tok[0].isdigit():
            out.append(float(tok.replace(",", "")))
        elif tok in _WORDS:
            out.append(_WORDS[tok])
    return sorted(out)


_WORD = re.compile(r"\b(" + "|".join(_WORDS) + r")\b")


def _canonical(span: str) -> str:
    """Span for the token F1: currency and percent signs removed, number words written as numerals."""
    s = _CURRENCY.sub(" ", (span or "").lower())
    return _WORD.sub(lambda m: f"{_WORDS[m.group(1)]:g}", s)


def answers_match(a: str, b: str, f1_threshold: float = 0.5) -> bool:
    if not a or not b:
        return False
    if numbers(a) != numbers(b):
        return False
    return token_f1(_canonical(a), _canonical(b)) >= f1_threshold


def gates(answers: Sequence[str], owners: Sequence[str], source_pi: Sequence[float], k: int,
          pi_min: float = 1.0, f1_threshold: float = 0.5,
          match: Callable[[str, str, float], bool] = answers_match) -> List[int]:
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
            if match(answers[i], answers[j], f1_threshold):
                support.add(owners[j])
        out.append(1 if len(support) >= k - 1 else 0)
    return out
