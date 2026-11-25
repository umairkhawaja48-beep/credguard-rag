"""M2: bounded and decaying Beta reputation (Equations 6-8), in contract-identical integer arithmetic.

    g_i <- lambda g_i + f(d) 1[correct]          b_i <- lambda b_i + rho f(d) 1[not correct]
    R_hat_i = min(R_max, (g_i + 1) / (g_i + b_i + 2))
"""
from __future__ import annotations

from dataclasses import dataclass

from .fixedpoint import SCALE, to_fp


@dataclass
class ReputationParams:
    lam: float = 0.98       # forgetting factor lambda
    rho: float = 2.0        # penalty weight rho
    r_max: float = 0.95     # reputation cap R_max
    rho_v: float = 1.0      # bad evidence added for a failed Merkle proof (M1)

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
    """Equation (8) as a float in [0, R_max]; computed from fixed-point g, b exactly like the contract's view."""
    v = (g + SCALE) * SCALE // (g + b + 2 * SCALE)
    return min(p.rmax_fp, v) / SCALE


def prop1_bound(j: int, p: ReputationParams, f_min: float = 1.0) -> float:
    """Right-hand side of Proposition 1 (real arithmetic) after j consecutive wrong answers."""
    G = 1.0 / (1.0 - p.lam)
    lj = p.lam ** j
    return (lj * G + 1.0) / (lj * G + p.rho * f_min * (1 - lj) / (1 - p.lam) + 2.0)
