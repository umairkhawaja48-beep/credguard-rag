"""M2: bounded and decaying Beta reputation (Equations 7-9), in contract-identical integer arithmetic.

    g_i <- lambda g_i + F_i 1[correct]           b_i <- lambda b_i + rho F_i 1[not correct]
    applied once per feedback event to each source with F_i = max f(d) > 0 over its selected documents (Algorithm 2)
    R_hat_i = min(R_max, (g_i + 1) / (g_i + b_i + 2))
"""
from __future__ import annotations

from dataclasses import dataclass

from .fixedpoint import SCALE, to_fp


@dataclass
class ReputationParams:
    lam: float = 0.98
    rho: float = 2.0
    r_max: float = 0.95
    rho_v: float = 1.0

    @property
    def lam_fp(self) -> int: return to_fp(self.lam)
    @property
    def rho_fp(self) -> int: return to_fp(self.rho)
    @property
    def rmax_fp(self) -> int: return to_fp(self.r_max)
    @property
    def rhov_fp(self) -> int: return to_fp(self.rho_v)


def update_evidence(g: int, b: int, f_fp: int, correct: bool, p: ReputationParams) -> tuple[int, int]:
    """One feedback event for one document. All arguments in fixed point; integer floor division as in Solidity."""
    g = g * p.lam_fp // SCALE + (f_fp if correct else 0)
    b = b * p.lam_fp // SCALE + (0 if correct else f_fp * p.rho_fp // SCALE)
    return g, b


def r_hat(g: int, b: int, p: ReputationParams) -> float:
    """Equation (9) as a float in [0, R_max]; computed from fixed-point g, b exactly like the contract's view."""
    v = (g + SCALE) * SCALE // (g + b + 2 * SCALE)
    return min(p.rmax_fp, v) / SCALE


def prop1_bound(j: int, p: ReputationParams, f_min: float = 1.0) -> float:
    """Right-hand side of Proposition 1, Equation (10) (real arithmetic), after j consecutive wrong answers."""
    G = 1.0 / (1.0 - p.lam)
    lj = p.lam ** j
    return (lj * G + 1.0) / (lj * G + p.rho * f_min * (1 - lj) / (1 - p.lam) + 2.0)


def prop2_bound(correct_flags, p: ReputationParams, f_min: float = 1.0) -> float:
    """Right-hand side of Proposition 2, Equation (11) (real arithmetic), capped at R_max.

    correct_flags: the source's feedback events in time order (True = correct answer). Holds for any sequence;
    with equality (up to fixed-point rounding) when F_i = f_min = 1 in every event and no Merkle proof failed."""
    n = len(correct_flags)
    if n == 0:
        return min(p.r_max, 0.5)
    g_n = (1 - p.lam ** n) / (1 - p.lam)
    w = sum(p.lam ** l for l, c in enumerate(reversed(correct_flags)) if not c) / g_n
    return min(p.r_max, ((1 - w) * g_n + 1.0) / (((1 - w) + p.rho * f_min * w) * g_n + 2.0))
