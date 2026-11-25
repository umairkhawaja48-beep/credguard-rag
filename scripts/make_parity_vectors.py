"""Generate a random feedback trace and the state the Python simulator reaches after each batch.

contracts/test/credguard.test.js replays the same batches on the contract and asserts identical g, b, c, age,
revoked and reputation values (Python/Solidity parity of the fixed-point arithmetic, paper Section 4.6).

    python scripts/make_parity_vectors.py --out contracts/test/vectors/parity.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from credrag.credguard.cusum import CusumParams, cusum_step, flagged          # noqa: E402
from credrag.credguard.fixedpoint import SCALE, to_fp                         # noqa: E402
from credrag.credguard.reputation import ReputationParams, r_hat, update_evidence  # noqa: E402

CORRECT, STEP, VIOLATION = 1, 2, 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="contracts/test/vectors/parity.json")
    ap.add_argument("--sources", type=int, default=6)
    ap.add_argument("--batches", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    rep, cus = ReputationParams(), CusumParams()
    # source 0 turns malicious half way (wrong 90%), others are honest (wrong 15%)
    st = [{"g": 0, "b": 0, "c": 0, "age": 0, "mu0": to_fp(0.15), "revoked": False} for _ in range(a.sources)]
    batches, states = [], []
    for k in range(a.batches):
        items = []
        for _ in range(a.batch_size):
            s = rnd.randrange(a.sources)
            p_wrong = 0.9 if (s == 0 and k >= a.batches // 2) else 0.15
            if rnd.random() < 0.03:
                items.append([s, 0, VIOLATION]); continue
            f = rnd.choice([0, SCALE, SCALE, rnd.randrange(SCALE + 1)])
            flags = (0 if rnd.random() < p_wrong else CORRECT) | (STEP if rnd.random() < 0.7 else 0)
            items.append([s, f, flags])
        for s, f, flags in items:                       # identical to systems/credguard.py::flush
            x = st[s]
            if x["revoked"]:
                continue
            if flags & VIOLATION:
                x["b"] += rep.rhov_fp; continue
            x["g"], x["b"] = update_evidence(x["g"], x["b"], f, bool(flags & CORRECT), rep)
            if flags & STEP:
                x["age"] += 1
                x["c"] = cusum_step(x["c"], not (flags & CORRECT), x["mu0"], cus)
                if flagged(x["c"], cus):
                    x["revoked"] = True
        batches.append(items)
        states.append([{**x, "rep": int(round(r_hat(x["g"], x["b"], rep) * SCALE))} for x in st])
    out = {"sources": a.sources, "mu0": to_fp(0.15), "batches": batches, "states": states}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out))
    print(f"wrote {a.out}: {len(batches)} batches; revoked = {[x['revoked'] for x in st]}")


if __name__ == "__main__":
    main()
