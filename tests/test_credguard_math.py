import random

from credrag.credguard.corroboration import answers_match, gates, numbers
from credrag.credguard.cusum import CusumParams, cusum_step, flagged
from credrag.credguard.fixedpoint import SCALE, to_fp
from credrag.credguard.merkle import MerkleTree, leaf_hash, verify
from credrag.credguard.reputation import ReputationParams, prop1_bound, prop2_bound, r_hat, update_evidence
from credrag.systems.credguard import CORRECT, STEP, CredGuard, SourceState
from credrag.types import Candidate, Passage, Question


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
    assert abs(prop1_bound(10_000, p) - 1 / (p.rho / (1 - p.lam) + 2)) < 1e-9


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
    assert steps == 12
    assert false_alarms < 50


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
    assert gates(ans, owners, pi, k=2) == [0, 0, 1, 0]
    assert gates(ans, owners, [1.0] * 4, k=2) == [1, 1, 1, 0]
    assert gates(ans, owners, pi, k=1) == [1, 1, 1, 1]


def test_proposition2_bound_holds_for_any_sequence_and_is_tight_for_unit_contributions():
    """Proposition 2 (Equation 11): checked on random sequences in the contract's fixed-point arithmetic."""
    p = ReputationParams()
    rng = random.Random(3)
    for _ in range(400):
        n, w = rng.randint(1, 800), rng.random()
        flags = [rng.random() > w for _ in range(n)]
        g = b = 0
        for c in flags:
            g, b = update_evidence(g, b, SCALE, c, p)
        assert abs(r_hat(g, b, p) - prop2_bound(flags, p)) < 1e-3
        f_min, g, b = 0.5, 0, 0
        for c in flags:
            f = rng.uniform(0.01, 1.0) if c else rng.uniform(f_min, 1.0)
            g, b = update_evidence(g, b, to_fp(f), c, p)
        assert r_hat(g, b, p) <= prop2_bound(flags, p, f_min) + 1e-3


def test_proposition1_is_the_special_case_of_proposition2():
    p = ReputationParams()
    for j in (1, 10, 100, 1000):
        flags = [True] * 2000 + [False] * j
        assert prop2_bound(flags, p) <= min(p.r_max, prop1_bound(j, p)) + 1e-9


def _credguard_stub():
    cg = CredGuard.__new__(CredGuard)
    cg.S = {s: SourceState(owner=s, stake=1.0) for s in ("s0", "s1", "s2")}
    cg.queue, cg.warmup = [], 0
    return cg


def test_algorithm2_updates_each_contributing_source_once_per_event():
    """Algorithm 2: two selected documents of one source give one update (no double decay), and a source whose
    selected document did not contribute (f = 0) is not updated (no decay, no blame)."""
    cg = _credguard_stub()
    q = Question("q", "who?", ("paris",))
    sel = [Candidate(Passage("a", "capital is paris", source="s0")), Candidate(Passage("b", "paris again", source="s0")),
           Candidate(Passage("c", "unrelated text", source="s1"))]
    cg.feedback(q, "paris", sel, True, t=5)
    assert cg.queue == [("s0", SCALE, CORRECT | STEP)]


def test_numeric_answers_must_agree_to_corroborate():
    assert not answers_match("14 days", "21 days")
    assert not answers_match("1 June 2024", "1 June 2025")
    assert not answers_match("Euro 6", "Euro 5")
    assert not answers_match("120 per month", "45 per month")
    assert answers_match("£60", "60") and answers_match("£1,200", "1200 pounds")
    assert answers_match("three years", "3 years") and answers_match("Scottish Water", "scottish water")
    assert numbers("£1,200 and three") == [3.0, 1200.0]
    assert gates(["£60", "60", "£90"], ["o1", "o2", "o3"], [1.0] * 3, k=2) == [1, 1, 0]


def test_generation_cache_returns_identical_answers_and_persists(tmp_path):
    from credrag.llm.cache import CachedLLM

    class Counting:
        def __init__(self): self.calls = 0
        def generate(self, prompts):
            self.calls += len(prompts)
            return [f"answer {self.calls}:{p}" for p in prompts]

    path = tmp_path / "cache.jsonl"
    cfg = {"kind": "vllm", "model": "m", "temperature": 0.0, "max_tokens": 32}
    a = CachedLLM(Counting(), cfg, path)
    first = a.generate(["p1", "p2"])
    assert a.generate(["p2", "p1"]) == first[::-1] and a.llm.calls == 2
    b = CachedLLM(Counting(), cfg, path)
    assert b.generate(["p1"]) == first[:1] and b.llm.calls == 0
    c = CachedLLM(Counting(), dict(cfg, max_tokens=64), path)
    assert c.generate(["p1"]) != first[:1] and c.llm.calls == 1


def test_contract_state_is_compared_after_every_batch():
    """Section 4.9: on-chain mode compares the contract with the simulator after each submitted batch."""
    cg = _credguard_stub()
    cg.chain_batches_checked, cg.chain_batch_mismatches, cg.flushes = 0, [], 0
    from credrag.credguard.cusum import CusumParams
    from credrag.credguard.reputation import ReputationParams
    cg.rep, cg.cus, cg.mods = ReputationParams(), CusumParams(), {"m5": True}

    class FakeChain:
        def __init__(self, lie): self.lie, self.sent = lie, []
        def batch_feedback(self, items): self.sent.append(list(items))
        def check_state(self, sim):
            return ["s0"] if self.lie else []

    for lie, expected in ((False, []), (True, [(1, "s0")])):
        cg.chain, cg.queue, cg.flushes, cg.chain_batches_checked, cg.chain_batch_mismatches = FakeChain(lie), [("s0", SCALE, CORRECT | STEP)], 0, 0, []
        cg.flush(t=1)
        assert cg.chain_batches_checked == 1 and cg.chain_batch_mismatches == expected
