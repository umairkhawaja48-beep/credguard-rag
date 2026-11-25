"""Step 2h: compare a pilot run with the authors' log for the same questions.
Usage: python pilot_compare.py /path/to/Reliable-dRAG out/pilot.jsonl
Prints: seconds per question, projected full-run time, answer agreement, correctness agreement,
and the first/last chain reliability scores next to the authors' scores for the same index.
"""
import sys, json, statistics
from pathlib import Path
repo, mine = Path(sys.argv[1]), Path(sys.argv[2])
auth = [json.loads(l) for l in open(repo / "result/dRAG_polluted_token_llama32-3B.jsonl", encoding="utf-8")]
rows = [json.loads(l) for l in open(mine, encoding="utf-8")]
n = len(rows)
secs = [r["seconds"] for r in rows]
print(f"questions run: {n}   mean {statistics.mean(secs):.1f} s/question   projected full run (1334): {statistics.mean(secs)*1334/3600:.1f} h")
norm = lambda x: (x or "").lower().strip()
same_ans = sum(norm(r["response"]) == norm(auth[r["idx"]].get("response")) for r in rows)
same_cor = sum(bool(r["correctness"]) == bool(auth[r["idx"]]["correctness"]) for r in rows)
print(f"same answer as the authors: {same_ans}/{n}   same correct/incorrect: {same_cor}/{n}")
print(f"my accuracy on these: {100*sum(bool(r['correctness']) for r in rows)/n:.1f}%   authors': {100*sum(bool(auth[r['idx']]['correctness']) for r in rows)/n:.1f}%")
def short(d): return {k.split('.')[-1]: round(v, 3) for k, v in d.items()}
for tag, i in (("first", 0), ("last", n - 1)):
    r = rows[i]
    print(f"[{tag}, idx {r['idx']}] mine: {short({k: v/1000 for k, v in r['chain_reliability'].items()})}")
    print(f"[{tag}, idx {r['idx']}] authors: {short(auth[r['idx']]['reliability_scores'])}")
print("sample answers (mine | authors | gold):")
for r in rows[:8]:
    print(" ", repr(r["response"]), "|", repr(auth[r["idx"]].get("response")), "|", r["answers"][:2])
