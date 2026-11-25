"""M3: probation and stake (Equation 10): pi_i = min(1, age_i / tau) * min(1, stake_i / kappa_stake).
Documents committed in a later epoch e re-enter probation: pi_epoch(d) = min(1, (age_i - age_at_anchor_e) / tau)."""
from __future__ import annotations


def probation(age: int, stake: float, tau: int, kappa_stake: float) -> float:
    a = 1.0 if tau <= 0 else min(1.0, age / tau)
    s = 1.0 if kappa_stake <= 0 else min(1.0, stake / kappa_stake)
    return a * s


def epoch_probation(age: int, age_at_anchor: int, tau: int) -> float:
    if tau <= 0:
        return 1.0
    return min(1.0, max(0, age - age_at_anchor) / tau)
