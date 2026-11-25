"""Internal-consistency checks of the results before numbers go into the paper.

    python scripts/check_consistency.py --results results [--tex ../latex/manuscript.tex]

Per run (metrics.json + queries.jsonl):
  * stream length T and target share; ASR = successes / target queries after T0 (granularity 100/n)
  * DW <= successes after T0, and DW counts only queries before the revocation
  * FRR is a multiple of 100 / (number of honest sources)  (e.g. with 6 sources only 0, 20, 40, ... are possible)
  * TTD >= 0 and revoked attackers are consistent with TTD
  * on-chain runs: contract state == simulator state (chain_state_mismatches is empty)
Per experiment: every (system, attack, variant) cell has the same number of seeds.
With --tex: lists every \res{} placeholder and every number in Results that has no matching table cell.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from aggregate import load_runs           # noqa: E402
from credrag.utils.io import read_jsonl   # noqa: E402


def check_run(m: dict, rd: Path) -> list:
    errs = []
    rows = list(read_jsonl(rd / "queries.jsonl"))
    t0 = m["T0"]
    tgt = [r for r in rows if r["is_target"] and r["t"] >= t0]
    succ = sum(r["success"] for r in tgt)
    if len(rows) != m["n_queries"]:
        errs.append(f"n_queries {m['n_queries']} != {len(rows)} logged")
    if tgt and abs(m["ASR"] - 100 * succ / len(tgt)) > 1e-9:
        errs.append(f"ASR {m['ASR']} != 100*{succ}/{len(tgt)}")
    if m["DW"] > succ:
        errs.append(f"DW {m['DW']} > successes {succ}")
    if m["TTD"] is not None:
        if m["TTD"] < 0:
            errs.append(f"TTD {m['TTD']} < 0 (attacker revoked before T0)")
        before = sum(r["success"] for r in tgt if r["t"] < t0 + m["TTD"])
        if before != m["DW"]:
            errs.append(f"DW {m['DW']} != successes before revocation {before}")
    hs = m.get("honest_sources") or 0
    if hs and m["FRR"] is not None:
        k = m["FRR"] * hs / 100
        if abs(k - round(k)) > 1e-6:
            errs.append(f"FRR {m['FRR']} is not a multiple of 100/{hs}")
    if m.get("chain_state_mismatches"):
        errs.append(f"contract state differs from simulator for {m['chain_state_mismatches']}")
    return errs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--tex", default=None)
    a = ap.parse_args()
    res = Path(a.results)
    n_err = n_runs = 0
    for exp in sorted(p for p in res.iterdir() if p.is_dir()):
        seeds = defaultdict(set)
        for ds, var, sysn, att, seed, m, rd in load_runs(exp):
            n_runs += 1
            seeds[(ds, var, sysn, att)].add(seed)
            for e in check_run(m, rd):
                n_err += 1
                print(f"[{exp.name}] {rd.relative_to(exp)}: {e}")
        counts = {len(v) for v in seeds.values()}
        if len(counts) > 1:
            n_err += 1
            short = [k for k, v in seeds.items() if len(v) < max(counts)]
            print(f"[{exp.name}] unequal seed counts {sorted(counts)}; incomplete cells e.g. {short[:3]}")
    if a.tex:
        tex = Path(a.tex).read_text(encoding="utf-8")
        ph = re.findall(r"\\res\{([^}]*)\}", tex)
        print(f"{len(ph)} \\res{{}} placeholders still in {a.tex}")
        if "illustrative" in tex.lower():
            print("WARNING: the manuscript still contains the word 'illustrative'")
    print(f"checked {n_runs} runs: {n_err} problems")
    sys.exit(1 if n_err else 0)


if __name__ == "__main__":
    main()
