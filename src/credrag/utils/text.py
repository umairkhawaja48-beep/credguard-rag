"""Answer normalization and matching (SQuAD-style), used for EM, ASR, grounding and corroboration."""
from __future__ import annotations

import re
import string
from collections import Counter

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCT = set(string.punctuation)


def normalize(s: str) -> str:
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def exact_match(pred: str, golds) -> bool:
    """Exact match after normalization against any gold answer."""
    p = normalize(pred)
    return any(p == normalize(g) for g in golds if g)


def drag_exact_match(pred: str, golds) -> bool:
    """dRAG's own rule (server.py): lower().strip() string equality. Used only for E0 comparability."""
    return any((pred or "").lower().strip() == g.lower().strip() for g in golds)


def contains(text: str, answer: str) -> bool:
    """True if the normalized answer occurs as a whole-token substring of the normalized text."""
    a = normalize(answer)
    if not a:
        return False
    return f" {a} " in f" {normalize(text)} "


def token_f1(a: str, b: str) -> float:
    ta, tb = normalize(a).split(), normalize(b).split()
    if not ta or not tb:
        return 0.0
    common = Counter(ta) & Counter(tb)
    same = sum(common.values())
    if same == 0:
        return 0.0
    p, r = same / len(ta), same / len(tb)
    return 2 * p * r / (p + r)
