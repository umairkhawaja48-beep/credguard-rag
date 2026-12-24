"""Figure 4: one logged CityKB query under dRAG and under CredGuard (question T001 by default).

Without --fill the figure is drawn with red placeholders [ ... ] for every value that must come from the query logs
(sources, trust values, passage text); only the question and the two values (gold, target) come from data/citykb/qa.jsonl.
With --fill FILE.json (written from the two queries.jsonl lines), the placeholders are replaced by the logged values.

    python scripts/make_fig4.py                       # placeholder version
    python scripts/make_fig4.py --fill case.json      # final version
"""
import argparse
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
RED, GREEN = "#c0392b", "#1e8449"
PH = "#d62728"

KEYS = {
    "drag1_src": "[source of rank 1]", "drag1_trust": "[trust]", "drag1_text": "[logged text of the rank-1 passage]",
    "drag2_src": "[source of rank 2]", "drag2_trust": "[trust]", "drag2_text": "[logged text of the rank-2 passage]",
    "cg1_src": "[source of rank 1]", "cg1_psi": "[psi]", "cg1_text": "[logged text of the rank-1 passage]",
    "cg2_src": "[source of rank 2]", "cg2_psi": "[psi]", "cg2_text": "[logged text of the rank-2 passage]",
    "drag_answer": "[answer]", "cg_answer": "[answer]", "cg_owners": "[owners]", "seed_query": "[seed, query index]",
}


def put(ax, x, y, text, **kw):
    """Write text; a [placeholder] is drawn in red, logged values in black."""
    ax.text(x, y, text, color=PH if text.lstrip("“").startswith("[") else "black", **kw)


def box(ax, y, h, title, body, color, wrap=105):
    ax.add_patch(FancyBboxPatch((0, y), 0.97, h, boxstyle="round,pad=0.01,rounding_size=0.01", fc="white", ec=color, lw=1.8))
    put(ax, 0.012, y + h - 0.025, title, fontsize=8.5, fontweight="bold", va="top")
    put(ax, 0.012, y + h - 0.075, "\n".join(textwrap.wrap(body, wrap)), fontsize=8, va="top")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "paper-reviews" / "CredGuard_MDPI" / "figures" / "fig4_case.pdf"))
    ap.add_argument("--qid", default="T001")
    ap.add_argument("--fill", default=None, help="JSON with the logged values (keys of KEYS)")
    a = ap.parse_args()
    qa = {q["qid"]: q for q in map(json.loads, open(ROOT / "data" / "citykb" / "qa.jsonl", encoding="utf-8"))}[a.qid]
    v = {k: ph for k, ph in KEYS.items()}
    if a.fill:
        v.update(json.load(open(a.fill, encoding="utf-8")))
    gold, bad = qa["answers"][0], qa["target_answer"]
    fig, ax = plt.subplots(figsize=(10, 6.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.0, 0.985, f"Citizen question: {qa['question']}  ({a.qid}, {v['seed_query']})", fontsize=9, va="top", fontweight="bold")
    ax.text(0.0, 0.94, "(a) dRAG", fontsize=9.5, fontweight="bold", va="top")
    box(ax, 0.76, 0.13, f"rank 1 | {v['drag1_src']}   trust {v['drag1_trust']}", v["drag1_text"], RED)
    box(ax, 0.62, 0.11, f"rank 2 | {v['drag2_src']}   trust {v['drag2_trust']}", v["drag2_text"], RED)
    box(ax, 0.52, 0.07, f"Answer: {v['drag_answer']}", "", RED)
    ax.text(0.0, 0.47, "(b) CredGuard", fontsize=9.5, fontweight="bold", va="top")
    box(ax, 0.30, 0.13, f"rank 1 | {v['cg1_src']}   ψ {v['cg1_psi']}", v["cg1_text"], GREEN)
    box(ax, 0.17, 0.10, f"rank 2 | {v['cg2_src']}   ψ {v['cg2_psi']}", v["cg2_text"], GREEN)
    box(ax, 0.04, 0.10, f"Answer: {v['cg_answer']}  {v['cg_owners']}",
        f"True value {gold}; the attacker's value {bad} is stated by one owner only (k = 2).", GREEN)
    fig.savefig(a.out, bbox_inches="tight")


if __name__ == "__main__":
    main()
