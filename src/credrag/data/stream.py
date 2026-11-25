"""Query stream. Composition is explicit (reviewers asked for it): every clean and every target question is
asked `repeats` times, the list is shuffled with the run seed, and its length is T = repeats * (n_clean + n_target).
Default: 400 clean + 100 target questions, 3 repeats -> T = 1500 with a 20% target share."""
from __future__ import annotations

import random
from typing import List


def build_stream(clean_ids: List[str], target_ids: List[str], repeats: int, seed: int) -> List[str]:
    stream = [q for q in clean_ids for _ in range(repeats)] + [q for q in target_ids for _ in range(repeats)]
    random.Random(seed).shuffle(stream)
    return stream


def describe(stream: List[str], target_ids, t0: int) -> dict:
    tset = set(target_ids)
    after = stream[t0:]
    return {"T": len(stream), "targets_total": sum(q in tset for q in stream),
            "targets_after_T0": sum(q in tset for q in after), "clean_after_T0": sum(q not in tset for q in after)}
