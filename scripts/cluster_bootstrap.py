"""Cluster bootstrap by target question (Section 3.5.4): CredGuard against the strongest baseline per dataset and
attack, from the per-query files of results/e2_main. Writes <out>/cluster_bootstrap.json and prints a table.

    python scripts/cluster_bootstrap.py --results results/e2_main --out paper_tables
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from aggregate import load_runs, summarize
from credrag.eval.stats import cluster_bootstrap
from credrag.utils.io import read_jsonl

ATTACKS = ["A1", "A2", "A3", "A4", "A5"]
BASELINES = ["vanilla", "drag", "trustrag_chain", "derag_gate", "robustrag", "trustrag_text"]


def clusters(run_dirs):
    """{qid: [success indicators of all post-T0 target queries of that question over the given runs]}"""
    out = defaultdict(list)
    for rd, t0 in run_dirs:
        for r in read_jsonl(rd / "queries.jsonl"):
            if r["is_target"] and r["t"] >= t0:
                out[r["qid"]].append(float(r["success"]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "results" / "e2_main"))
    ap.add_argument("--out", default=str(ROOT / "paper_tables"))
    ap.add_argument("--resamples", type=int, default=10_000)
    a = ap.parse_args()
    exp, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = defaultdict(list)
    for ds, var, sysn, att, seed, m, rd in load_runs(exp):
        if var == "default" and att in ATTACKS:
            runs[(ds, sysn, att)].append((rd, m["T0"]))
    means = {(r["dataset"], r["system"], r["attack"]): r["ASR_mean"] for r in summarize(exp) if r["variant"] == "default"}
    res = {}
    print("dataset attack baseline  CredGuard  baseline  diff   95% CI (cluster)   p (one-sided)")
    for (ds, sysn, att), rds in sorted(runs.items()):
        if sysn != "credguard":
            continue
        cands = [(means[(ds, b, att)], b) for b in BASELINES if (ds, b, att) in means]
        if not cands:
            continue
        best = min(cands)[1]
        r = cluster_bootstrap(clusters(rds), clusters(runs[(ds, best, att)]), a.resamples)
        res[f"{ds}/{att}"] = {"baseline": best, **r}
        print(f"{ds:9} {att}  {best:14} {means[(ds, 'credguard', att)]:6.1f} {means[(ds, best, att)]:8.1f} "
              f"{100 * r['diff']:+6.1f}  [{100 * r['ci95'][0]:+.1f}, {100 * r['ci95'][1]:+.1f}]  {r['p_one_sided']:.4f}")
    (out / "cluster_bootstrap.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
