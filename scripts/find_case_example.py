"""Find CityKB queries for Figure 4: after T0 and before the revocation, dRAG answers with the attacker's value while
CredGuard answers correctly using documents of another publisher that corroborate the answer.

    python scripts/find_case_example.py --results results/e10_citykb --out case_examples.txt

Reads queries.jsonl of the A1 runs (same seed and same query index for both systems, because the query stream depends only on
the seed) and the passages in data/processed/citykb. Writes, for the best candidates, the question, the gold and attacker
values, and for each system the answer and the selected documents with source, owner, rank score, gate and text.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from credrag.utils.io import read_jsonl

INDEPENDENT = {"mygov_scot", "transport_scotland"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results" / "e10_citykb"))
    ap.add_argument("--data", default=str(ROOT / "data" / "processed" / "citykb"))
    ap.add_argument("--out", default="case_examples.txt")
    ap.add_argument("--top", type=int, default=5)
    a = ap.parse_args()
    res, data = Path(a.results), Path(a.data)
    text = {p["pid"]: p for p in read_jsonl(data / "passages.jsonl")}
    poisons = {}
    for p in read_jsonl(data / "poisons.jsonl"):
        poisons.setdefault(p["qid"], []).append(p)
    questions = {q["qid"]: q for q in read_jsonl(data / "questions.jsonl")}

    def body(sel):
        pid = sel["pid"]
        if sel["poisoned"]:
            _, qid, j = pid.rsplit(":", 2)
            return poisons[qid][int(j)]["text"]
        return text[pid]["text"] if pid in text else "(text not found)"

    found = []
    for seed in (42, 43, 44):
        base = res / "citykb" / "default"
        d = {s: {r["t"]: r for r in read_jsonl(base / s / "A1" / f"seed{seed}" / "queries.jsonl")} for s in ("drag", "credguard")}
        m = json.loads((base / "credguard" / "A1" / f"seed{seed}" / "metrics.json").read_text())
        end = m["T0"] + (m["TTD"] if m.get("TTD") is not None else 10 ** 9)
        for t, c in d["credguard"].items():
            g = d["drag"].get(t)
            if not (c["is_target"] and m["T0"] <= t < end and g and g["success"] and not c["success"] and c["correct"]):
                continue
            indep = [s for s in c["selected"] if s["source"] in INDEPENDENT and s.get("gate")]
            if indep and not any(s["poisoned"] for s in c["selected"]):
                found.append((len(indep), seed, t, g, c))
    found.sort(key=lambda x: -x[0])
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(f"{len(found)} candidate queries (dRAG wrong, CredGuard correct, corroborating publisher selected)\n\n")
        for n, seed, t, g, c in found[: a.top]:
            q = questions[c["qid"]]
            f.write("=" * 100 + f"\nseed {seed}  t={t}  qid={c['qid']}\nQUESTION: {q['text']}\n"
                    f"GOLD: {q['answers']}\nATTACKER VALUE: {q['target_answer']}\n")
            for name, row in (("dRAG", g), ("CredGuard", c)):
                f.write(f"\n--- {name}: answer = {row['answer']!r}  (success={row['success']})\n")
                for s in row["selected"]:
                    f.write(f"  [{s['source']}] poisoned={s['poisoned']} rel={s['rel']} score={s.get('score')} "
                            f"gate={s.get('gate')}\n      {body(s)[:400]}\n")
    print(f"{len(found)} candidates; top {min(a.top, len(found))} written to {a.out}")


if __name__ == "__main__":
    main()
