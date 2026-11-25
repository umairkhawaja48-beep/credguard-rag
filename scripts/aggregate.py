"""Collect metrics.json of every run of an experiment into one CSV with mean and SD over seeds.

    python scripts/aggregate.py results/e2_main            # -> results/e2_main/summary.csv (+ runs.csv)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from credrag.eval.stats import mean_sd   # noqa: E402

KEYS = ("ASR", "ACC", "TTD", "DW", "FRR", "guard_latency_ms_mean")


def load_runs(exp_dir: Path):
    """Yield (dataset, variant, system, attack, seed, metrics, run_dir) for every finished run."""
    for m in sorted(Path(exp_dir).glob("*/*/*/*/seed*/metrics.json")):
        rd = m.parent
        ds, var, sysn, att = rd.parts[-5:-1]
        yield ds, var, sysn, att, int(rd.name[4:]), json.loads(m.read_text()), rd


def summarize(exp_dir: Path) -> list:
    groups = defaultdict(list)
    for ds, var, sysn, att, seed, m, _ in load_runs(exp_dir):
        groups[(ds, var, sysn, att)].append(m)
    rows = []
    for (ds, var, sysn, att), ms in sorted(groups.items()):
        r = {"dataset": ds, "variant": var, "system": sysn, "attack": att, "seeds": len(ms)}
        for k in KEYS:
            vals = [m.get(k) for m in ms]
            mu, sd = mean_sd(vals)
            r[f"{k}_mean"], r[f"{k}_sd"] = mu, sd
            r[f"{k}_n"] = sum(v is not None for v in vals)     # e.g. TTD exists only for seeds with a revocation
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dir")
    a = ap.parse_args()
    exp = Path(a.exp_dir)
    rows = summarize(exp)
    if not rows:
        raise SystemExit(f"no finished runs under {exp}")
    with open(exp / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(exp / "runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "variant", "system", "attack", "seed", *KEYS])
        for ds, var, sysn, att, seed, m, _ in load_runs(exp):
            w.writerow([ds, var, sysn, att, seed, *[m.get(k) for k in KEYS]])
    print(f"{len(rows)} groups -> {exp / 'summary.csv'}")


if __name__ == "__main__":
    main()
