"""Step 2k: accuracy of one or more runs, on the same scored set as dRAG Table 1
(questions after the first 500 of the stream).
Usage: python score_e0.py out/drag_3b_seed42.jsonl [more runs ...]
"""
import sys, json, math, statistics

WARMUP = 500
accs = []
for path in sys.argv[1:]:
    rows = sorted((json.loads(l) for l in open(path, encoding="utf-8")), key=lambda r: r["idx"])
    scored = [r for r in rows if r["idx"] >= WARMUP]
    c = [bool(r["correctness"]) for r in scored]
    acc = 100 * sum(c) / len(c)
    se = 100 * math.sqrt((acc / 100) * (1 - acc / 100) / len(c))
    accs.append(acc)
    print(f"{path}: accuracy after {WARMUP} = {acc:.2f}  (n={len(c)}, standard error {se:.2f}; all {len(rows)} rows: "
          f"{100 * sum(r['correctness'] for r in rows) / len(rows):.2f})")
if len(accs) > 1:
    print(f"mean {statistics.mean(accs):.2f}  SD {statistics.stdev(accs):.2f}  over {len(accs)} runs")
