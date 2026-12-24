"""M3: probation and stake (Equation 12): pi_i = min(1, age_i / tau) * min(1, stake_i / kappa_s), where age_i counts the
feedback events in which s_i contributed. Documents committed in a later epoch e re-enter probation at the document
level: pi_ep(d) = min(1, (age_i - a_i(d)) / tau), a_i(d) = age of s_i when the epoch of d's current version was anchored.
Effective trust of a document (Equation 12): psi_i(d) = R_hat_i * pi_i * pi_ep(d)."""
from __future__ import annotations


def probation(age: int, stake: float, tau: int, kappa_stake: float) -> float:
    a = 1.0 if tau <= 0 else min(1.0, age / tau)
    s = 1.0 if kappa_stake <= 0 else min(1.0, stake / kappa_stake)
    return a * s


def epoch_probation(age: int, age_at_anchor: int, tau: int) -> float:
    if tau <= 0:
        return 1.0
    return min(1.0, max(0, age - age_at_anchor) / tau)
