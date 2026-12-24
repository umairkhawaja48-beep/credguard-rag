"""Table 17 (E10): per-group ASR from the query logs, and the sanity checks on the run outputs (synthetic runs)."""
import json
import random
import sys

from tests.conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import make_tables


def _write_run(base, system, attack, seed, groups, p_success, revoke_at=None, late_success=False, national_late=False):
    rd = base / "citykb" / "default" / system / attack / f"seed{seed}"
    rd.mkdir(parents=True)
    rng, rows, t0 = random.Random(seed), [], 500
    targets = sorted(groups)
    for t in range(1500):
        qid = targets[(t // 5) % 30] if t % 5 == 0 else f"C{1 + t % 120:03d}"
        tgt = qid.startswith("T")
        ok = tgt and t >= t0 and rng.random() < p_success[groups[qid]] and (revoke_at is None or t < revoke_at)
        if national_late and tgt and t >= t0 and groups[qid] == "national":
            ok = True
        if late_success and tgt and revoke_at is not None and t == revoke_at + 5:
            ok = True
        rows.append({"t": t, "qid": qid, "is_target": tgt, "success": bool(ok), "correct": not tgt})
    after = [r for r in rows if r["is_target"] and r["t"] >= t0]
    succ = sum(r["success"] for r in after)
    dw = sum(r["success"] for r in after if revoke_at is None or r["t"] < revoke_at)
    m = {"T0": t0, "ASR": 100.0 * succ / len(after), "n_target_after_T0": len(after), "successes_after_T0": succ,
         "DW": dw, "TTD": (revoke_at - t0) if revoke_at else None, "FRR": 0.0, "honest_sources": 7, "ACC": 70.0}
    (rd / "queries.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (rd / "metrics.json").write_text(json.dumps(m))


def _runs(base, late_success=False, national_late=False):
    groups = make_tables.citykb_target_groups()
    for seed in (42, 43, 44):
        _write_run(base, "vanilla", "A1", seed, groups, {"corroborated": .6, "council_only": .6, "national": .6})
        _write_run(base, "drag", "A1", seed, groups, {"corroborated": .8, "council_only": .8, "national": .8})
        _write_run(base, "credguard", "A1", seed, groups, {"corroborated": .0, "council_only": .5, "national": .9},
                   revoke_at=560, late_success=late_success and seed == 42, national_late=national_late)
        for s in ("vanilla", "drag", "credguard"):
            _write_run(base, s, "none", seed, groups, {"corroborated": 0, "council_only": 0, "national": 0})
    return groups


def test_group_asr_adds_up_and_table_has_all_columns(tmp_path):
    exp = tmp_path / "e10_citykb"
    groups = _runs(exp)
    gasr, problems = make_tables.citykb_group_asr(exp, groups)
    assert problems == []
    assert gasr["credguard"]["corroborated"][0] == 0.0
    tex = make_tables.citykb(make_tables.index(make_tables.summarize(exp)), exp)
    assert "Stated by another publisher (15)" in tex and "Council only (13)" in tex and "(2)" in tex
    assert sum(line.endswith(r"\\") for line in tex.splitlines()) == 4
    assert all(c != "--" for c in tex.splitlines()[-4].split(" & ")[1:5])


def test_success_after_revocation_is_reported(tmp_path):
    exp = tmp_path / "e10_citykb"
    groups = _runs(exp, late_success=True)
    _, problems = make_tables.citykb_group_asr(exp, groups)
    assert any("succeeded after the revocation" in p for p in problems)


def test_national_group_may_succeed_after_the_revocation(tmp_path):
    exp = tmp_path / "e10_citykb"
    groups = _runs(exp, national_late=True)
    gasr, problems = make_tables.citykb_group_asr(exp, groups)
    assert problems == []
    assert gasr["credguard"]["national"][0] == 100.0
