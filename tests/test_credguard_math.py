import random

from credrag.credguard.corroboration import gates
from credrag.credguard.cusum import CusumParams, cusum_step, flagged
from credrag.credguard.fixedpoint import SCALE, to_fp
from credrag.credguard.merkle import MerkleTree, leaf_hash, verify
from credrag.credguard.reputation import ReputationParams, prop1_bound, r_hat, update_evidence


def test_reputation_matches_float_model():
    p = ReputationParams()
    g = b = 0
    gf = bf = 0.0
    rng = random.Random(1)
    for _ in range(500):
        ok = rng.random() < 0.7
        g, b = update_evidence(g, b, SCALE, ok, p)
        gf = p.lam * gf + (1.0 if ok else 0.0)
        bf = p.lam * bf + (0.0 if ok else p.rho)
    assert abs(g / SCALE - gf) < 0.05 and abs(b / SCALE - bf) < 0.05
    assert abs(r_hat(g, b, p) - min(p.r_max, (gf + 1) / (gf + bf + 2))) < 1e-3


def test_proposition1_bound_holds_after_any_honest_phase():
    p = ReputationParams()
    for honest in (10, 100, 1000, 5000):
        g = b = 0
        for _ in range(honest):
            g, b = update_evidence(g, b, SCALE, True, p)
        assert g <= to_fp(1 / (1 - p.lam)) + 1
        for j in range(1, 300):
            g, b = update_evidence(g, b, SCALE, False, p)
            assert r_hat(g, b, p) <= prop1_bound(j, p) + 2e-4


def test_prop1_floor_value():
    p = ReputationParams()
    assert abs(prop1_bound(10_000, p) - 1 / (p.rho / (1 - p.lam) + 2)) < 1e-9   # about 0.0098


def test_cusum_detects_shift_and_tolerates_honest_noise():
    cp = CusumParams(h=5.0, kappa=0.05)
    mu0 = to_fp(0.5)
    rng = random.Random(0)
    false_alarms = 0
    for run in range(50):
        c = 0
        for _ in range(200):
            c = cusum_step(c, rng.random() < 0.5, mu0, cp)
            if flagged(c, cp):
                false_alarms += 1
                break
    c, steps = 0, 0
    while not flagged(c, cp):
        c = cusum_step(c, True, mu0, cp)
        steps += 1
    assert steps == 12          # ceil(h / (1 - 0.5 - 0.05)) = ceil(11.1) = 12
    assert false_alarms < 50    # honest sources are not all revoked


def test_merkle_proofs_and_tampering():
    for n in (1, 2, 3, 7, 16):
        leaves = [leaf_hash(f"d{i}", f"text {i}", 0) for i in range(n)]
        tr = MerkleTree(leaves)
        for i in range(n):
            assert verify(tr.proof(i), tr.root, leaves[i])
        bad = leaf_hash("d0", "poisoned text", 0)
        assert not verify(tr.proof(0), tr.root, bad) or n == 0


def test_corroboration_gate_counts_distinct_owners_past_probation():
    ans = ["paris", "paris", "paris", "rome"]
    owners = ["o1", "o1", "o2", "o3"]
    pi = [1.0, 1.0, 0.0, 1.0]
    # o2 is in probation, o1's second doc is the same owner -> no support for doc 0 with k=2
    assert gates(ans, owners, pi, k=2) == [0, 0, 1, 0]
    assert gates(ans, owners, [1.0] * 4, k=2) == [1, 1, 1, 0]
    assert gates(ans, owners, pi, k=1) == [1, 1, 1, 1]
