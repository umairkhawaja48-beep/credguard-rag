"""Fixed-point convention shared with the Solidity contract: real value x is stored as round(x * SCALE)."""
SCALE = 10_000


def to_fp(x: float) -> int:
    return int(round(x * SCALE))


def from_fp(v: int) -> float:
    return v / SCALE
