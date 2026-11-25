"""M5: one-sided CUSUM change detector on the error indicator x_t (Equation 12), per source:

    C_i <- max(0, C_i + x_t - mu0_i - kappa_c), flag when C_i > h.

mu0_i is the error rate of source i in the warm-up events in which it contributed (f(d) > 0).
"""
from __future__ import annotations

from dataclasses import dataclass

from .fixedpoint import SCALE, to_fp


@dataclass
class CusumParams:
    h: float = 5.0
    kappa: float = 0.05
    mu0_default: float = 0.5   # used until a source has warm-up data
    mu0_min_events: int = 10   # fewer warm-up events than this -> mu0_default

    @property
    def h_fp(self) -> int: return to_fp(self.h)
    @property
    def kappa_fp(self) -> int: return to_fp(self.kappa)


def cusum_step(c: int, wrong: bool, mu0_fp: int, p: CusumParams) -> int:
    return max(0, c + (SCALE if wrong else 0) - mu0_fp - p.kappa_fp)


def flagged(c: int, p: CusumParams) -> bool:
    return c > p.h_fp


def estimate_mu0(n_wrong: int, n_events: int, p: CusumParams) -> int:
    if n_events < p.mu0_min_events:
        return to_fp(p.mu0_default)
    return n_wrong * SCALE // n_events
