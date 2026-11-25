"""Run one experiment (a grid of runs) from a YAML file in configs/experiments/.

    python scripts/run_experiment.py --config configs/experiments/e2_main.yaml
    python scripts/run_experiment.py --config configs/experiments/e2_main.yaml --only dataset=nq system=credguard
    python scripts/run_experiment.py --config configs/experiments/toy.yaml --set llm.kind=mock seed=1

An experiment file inherits configs/default.yaml and adds a `grid:` section:

    grid:
      datasets: [nq, hotpotqa, msmarco]
      systems:  [vanilla, drag, credguard]
      attacks:  [none, A1, A2]
      seeds:    [42, 43, 44]
      variants:                         # optional named override sets (ablations, sweeps)
        - {name: full, set: {}}
        - {name: no_m4, set: {system.credguard.m4: false}, attacks: [A3, A4]}   # optional restriction
      sweeps:                           # optional: one variant per value of a parameter
        - {param: system.trust_weight, values: [0.1, 0.3, 0.5, 0.7, 0.9], attacks: [A1]}

Each run writes results/<experiment>/<dataset>/<variant>/<system>/<attack>/seed<seed>/ (see src/credrag/runner.py).
Runs whose metrics.json already exists are skipped, so an interrupted Kaggle session can simply be restarted.
Models are loaded once per (dataset, retrieval, LLM) combination and reused by all runs that share them.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from credrag.config import _merge, load_config, parse_overrides   # noqa: E402
from credrag.data.dataset import load_dataset                     # noqa: E402
from credrag.runner import Components, run                         # noqa: E402


def expand(cfg: dict):
    g = cfg.get("grid", {})
    variants = list(g.get("variants", [{"name": "default", "set": {}}]))
    for sw in g.get("sweeps", []):
        for v in sw["values"]:
            variants.append({"name": f"{sw['param'].split('.')[-1]}={v}", "set": {sw["param"]: v}, "sweep": sw["param"],
                             **{k: sw[k] for k in ("attacks", "systems") if k in sw}})
    combos = []
    for var in variants:      # a variant or sweep may restrict the systems or attacks it is run with
        combos += itertools.product(g.get("datasets", [cfg["data"]["name"]]), [var],
                                    var.get("systems", g.get("systems", [cfg["system"]["name"]])),
                                    var.get("attacks", g.get("attacks", [cfg["attack"]["name"]])),
                                    g.get("seeds", [cfg["seed"]]))
    for ds, var, sysn, att, seed in combos:
        c = copy.deepcopy(cfg)
        c.pop("grid", None)
        c = _merge(c, parse_overrides([f"{k}={json.dumps(v)}" for k, v in var.get("set", {}).items()]))
        c["data"]["name"], c["system"]["name"], c["attack"]["name"], c["seed"] = ds, sysn, att, int(seed)
        c["llm"]["seed"] = int(seed)
        c["variant"] = var["name"]
        cache = c.get("retrieval", {}).get("cache")
        if cache:
            c["retrieval"]["cache"] = str(ROOT / cache.replace("${dataset}", ds))
        if not Path(c["data"]["root"]).is_absolute():
            c["data"]["root"] = str(ROOT / c["data"]["root"])
        yield c


def run_dir(base: Path, c: dict) -> Path:
    return base / c["data"]["name"] / c["variant"] / c["system"]["name"] / c["attack"]["name"] / f"seed{c['seed']}"


def comp_key(c: dict) -> str:
    return json.dumps([c["data"]["name"], c["retrieval"], c.get("reranker"), c["llm"].get("model"),
                       c["llm"].get("kind"), c["llm"].get("quantization"), c.get("extractor")], sort_keys=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None, help="default: results/<experiment>")
    ap.add_argument("--set", nargs="*", default=[], help="overrides applied to every run, e.g. llm.max_tokens=16")
    ap.add_argument("--only", nargs="*", default=[], help="filters such as dataset=nq system=credguard attack=A1")
    ap.add_argument("--dry-run", action="store_true", help="list the runs without executing them")
    ap.add_argument("--force", action="store_true", help="re-run runs that already have metrics.json")
    a = ap.parse_args()

    cfg = load_config(a.config, parse_overrides(a.set))
    name = cfg.get("experiment", Path(a.config).stem)
    base = Path(a.out) if a.out else ROOT / "results" / name
    flt = dict(x.split("=", 1) for x in a.only)
    runs = [c for c in expand(cfg)
            if all(str({"dataset": c["data"]["name"], "system": c["system"]["name"], "attack": c["attack"]["name"],
                        "seed": c["seed"], "variant": c["variant"]}.get(k)) == v for k, v in flt.items())]
    print(f"[{name}] {len(runs)} runs -> {base}")
    if a.dry_run:
        for c in runs:
            print("  ", run_dir(base, c).relative_to(base))
        return

    datasets, comps = {}, {}
    t_all = time.time()
    for i, c in enumerate(runs, 1):
        out = run_dir(base, c)
        if (out / "metrics.json").exists() and not a.force:
            print(f"  [{i}/{len(runs)}] skip (done) {out.relative_to(base)}")
            continue
        dn = c["data"]["name"]
        if dn not in datasets:
            datasets[dn] = load_dataset(c["data"]["root"], dn)
        k = comp_key(c)
        if k not in comps:
            comps.clear()                       # keep at most one set of models on the GPU
            comps[k] = Components(c, datasets[dn])
        t = time.time()
        m = run(c, out, dataset=datasets[dn], comps=comps[k])
        fmt = lambda v: "-" if v is None else f"{v:.1f}"      # noqa: E731
        print(f"  [{i}/{len(runs)}] {out.relative_to(base)}  ASR={fmt(m['ASR'])} ACC={fmt(m['ACC'])} "
              f"TTD={m['TTD']} FRR={fmt(m['FRR'])}  ({time.time() - t:.0f}s)", flush=True)
    print(f"[{name}] done in {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
