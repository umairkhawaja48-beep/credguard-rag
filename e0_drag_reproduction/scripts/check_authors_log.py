"""Step 2a: recompute dRAG Table 1 (Llama-3.2-3B, token-level, MC-Shapley = 42.69)
from the authors' own log. No GPU needed.
Usage: python check_authors_log.py /path/to/Reliable-dRAG/result/dRAG_polluted_token_llama32-3B.jsonl
"""
import json, sys

WARMUP = 500  # dRAG Table 1 caption: "reported after 500 warmup queries"

rows = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8")]
correct = [bool(r["correctness"]) for r in rows]
after = correct[WARMUP:]
print(f"queries in log          : {len(rows)}")
print(f"accuracy, all queries   : {100 * sum(correct) / len(correct):.2f}")
print(f"accuracy after {WARMUP} warmup: {100 * sum(after) / len(after):.2f}  (paper: 42.69, n={len(after)})")
print("final reliability scores:")
for k, v in rows[-1]["reliability_scores"].items():
    print(f"  {k.split('.')[-1]:12s} {v:.3f}")
