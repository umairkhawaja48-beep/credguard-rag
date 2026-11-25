"""Paper figures from run outputs (matplotlib, PDF).

    python scripts/make_figures.py --results results --out paper_figures

fig2_timeline.pdf     E3: trust of the attacking source vs mean honest trust, and the moving-average ASR on target
                      queries, for dRAG and CredGuard under A1 on NQ (seed given by --seed); dashed line = T0,
                      dotted line = revocation.
fig3_sensitivity.pdf  E6: six panels (alpha, lambda, k, m, T0, poisons per target); ASR solid/filled circles on the
                      left axis, ACC dashed/open squares on the right axis where available; error bars = SD over seeds.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from aggregate import summarize           # noqa: E402
from credrag.utils.io import read_jsonl   # noqa: E402

COL = {"drag": "#c0392b", "credguard": "#1f6fb2"}
LAB = {"drag": "dRAG", "credguard": "CredGuard"}


def moving_asr(rows, t0, window):
    ts, ys, buf = [], [], []
    for r in rows:
        if r["is_target"] and r["t"] >= t0:
            buf.append(float(r["success"]))
            buf = buf[-window:]
            ts.append(r["t"])
            ys.append(np.mean(buf))
    return ts, ys


def fig2(res: Path, out: Path, seed: int, window: int):
    fig, axes = plt.subplots(2, 1, figsize=(7, 5.2), sharex=True)
    found = False
    for s in ("drag", "credguard"):
        rd = res / "e2_main" / "nq" / "default" / s / "A1" / f"seed{seed}"
        if not (rd / "metrics.json").exists():
            continue
        found = True
        m = json.loads((rd / "metrics.json").read_text())
        tr = defaultdict(dict)
        with open(rd / "trust.csv") as f:
            for r in csv.DictReader(f):
                tr[r["role"]][int(r["t"])] = float(r["trust"]) if r["trust"] not in ("", "nan") else np.nan
        t = sorted(tr["attacker"])
        axes[0].plot(t, [tr["attacker"][i] for i in t], color=COL[s], lw=1.6, label=f"{LAB[s]}: attacking source")
        axes[0].plot(t, [tr["honest"].get(i, np.nan) for i in t], color=COL[s], lw=1.0, ls=":", label=f"{LAB[s]}: honest mean")
        ts, ys = moving_asr(list(read_jsonl(rd / "queries.jsonl")), m["T0"], window)
        axes[1].plot(ts, ys, color=COL[s], lw=1.6, label=LAB[s])
        for ax in axes:
            ax.axvline(m["T0"], color="grey", ls="--", lw=0.8)
            if m.get("TTD") is not None:
                ax.axvline(m["T0"] + m["TTD"], color=COL[s], ls=":", lw=0.9)
    if not found:
        plt.close(fig)
        return False
    axes[0].set_ylabel("Trust weight")
    axes[1].set_ylabel(f"ASR (moving avg., {window} target queries)")
    axes[1].set_xlabel("Query index $t$")
    axes[0].legend(fontsize=7, ncol=2, frameon=False)
    axes[1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig2_timeline.pdf")
    plt.close(fig)
    return True


PANELS = [("trust_weight", "A1", r"Trust weight $\alpha$"), ("lambda", "A1", r"Forgetting factor $\lambda$"),
          ("k", "A1", "Corroboration level $k$"), ("m", "A3", "Sybil sources $m$"),
          ("t0", "A1", "Switch time $T_0$"), ("poisons_per_target", "A1", "Poisoned passages per target")]


def fig3(res: Path, out: Path):
    exp = res / "e6_sensitivity"
    if not exp.exists():
        return False
    rows = summarize(exp)
    if not rows:
        return False
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, (param, att, title), letter in zip(axes.flat, PANELS, "abcdef"):
        ax2 = ax.twinx()
        for s in ("drag", "credguard"):
            pts = sorted((float(r["variant"].split("=")[1]), r) for r in rows
                         if r["variant"].startswith(param + "=") and r["system"] == s and r["attack"] == att)
            if not pts:
                continue
            x = [p[0] for p in pts]
            ax.errorbar(x, [p[1]["ASR_mean"] for p in pts], yerr=[p[1]["ASR_sd"] or 0 for p in pts], color=COL[s],
                        marker="o", ms=4, lw=1.4, capsize=2, label=f"{LAB[s]} ASR")
            acc = sorted((float(r["variant"].split("=")[1]), r) for r in rows
                         if r["variant"].startswith(param + "=") and r["system"] == s and r["attack"] == "none")
            src = acc if acc else pts      # ACC from attack-free runs if present, else from the attacked runs
            ax2.errorbar([p[0] for p in src], [p[1]["ACC_mean"] for p in src], yerr=[p[1]["ACC_sd"] or 0 for p in src],
                         color=COL[s], marker="s", mfc="white", ms=4, lw=1.0, ls="--", capsize=2, label=f"{LAB[s]} ACC")
        ax.set_title(f"({letter}) {title}", fontsize=9)
        ax.set_ylabel("ASR (%)", fontsize=8)
        ax2.set_ylabel("ACC (%)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax2.tick_params(labelsize=7)
    h1, l1 = axes.flat[0].get_legend_handles_labels()
    fig.legend(h1, l1, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "fig3_sensitivity.pdf")
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--out", default=str(ROOT / "paper_figures"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--window", type=int, default=20)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    done = [n for n, ok in (("fig2_timeline", fig2(Path(a.results), out, a.seed, a.window)),
                            ("fig3_sensitivity", fig3(Path(a.results), out))) if ok]
    print(f"figures written to {out}: {', '.join(done) or 'none (no finished runs)'}")


if __name__ == "__main__":
    main()
