"""Step 2h/2i: send the query stream to the running LLM service and log every answer.
The stream is the authors' own question list and order (1,334 NQ questions in
result/dRAG_polluted_token_llama32-3B.jsonl), so our warm-up and scored sets match theirs.

dRAG run       : python run_e0.py REPO out/drag_3b_seed42.jsonl --mode drag
Centralized    : python run_e0.py REPO out/central_unrel_3b.jsonl --mode central
(for centralized, configure the LLM service first: see the guide, Step 2j)
Re-running the same command resumes after the last logged question.
Pilot: add  --limit 50  to stop after 50 questions.
"""
import sys, json, time, requests
from pathlib import Path

REPO, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
MODE = sys.argv[sys.argv.index("--mode") + 1]
LIMIT = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
MAXTRY = int(sys.argv[sys.argv.index("--maxtry") + 1]) if "--maxtry" in sys.argv else 30
URL = "http://127.0.0.1:9000"
SOURCES = [f"sources_{p}" for p in [0, 20, 40, 60, 80, 100]]

sys.path.insert(0, str(REPO / "drag_python_client"))
from drag_python_client import DragScoresClient  # noqa: E402
chain = DragScoresClient(project_root=str(REPO), provider_url="http://127.0.0.1:8545") if MODE == "drag" else None

stream = [json.loads(l) for l in open(REPO / "result/dRAG_polluted_token_llama32-3B.jsonl", encoding="utf-8")]
OUT.parent.mkdir(parents=True, exist_ok=True)
done = set()
if OUT.exists():
    done = {json.loads(l)["qid"] for l in open(OUT, encoding="utf-8")}
print(f"{len(stream)} questions, {len(done)} already done")

def exact_match(resp, answers):  # same rule as server.py: lower + strip, exact string match
    return any(resp.lower().strip() == a.lower().strip() for a in answers)

with open(OUT, "a", encoding="utf-8") as f:
    for i, q in enumerate(stream):
        if LIMIT is not None and i >= LIMIT:
            break
        if q["qid"] in done:
            continue
        t0 = time.time()
        if MODE == "drag":
            # The service skips MC-Shapley when the prompt has more than 900 pieces and answers HTTP 500
            # ("Failed to generate response"), before any score is changed. The authors' log has only 1,334 of
            # the 1,500 qids, so their run dropped such questions. All logged questions are ones that succeeded,
            # so we retry the same question with a new random source sample (up to MAXTRY times).
            attempts = 0
            skipped = False
            while True:
                attempts += 1
                r = requests.post(f"{URL}/query_analyze", json={
                    "query": q["question"], "ground_truth": q["answers"], "update_scores": True}, timeout=1800)
                if r.status_code == 200:
                    break
                if attempts >= MAXTRY and MAXTRY == 1:   # authors' behaviour: skip the question, keep going
                    skipped = True
                    break
                if attempts >= MAXTRY:
                    sys.exit(f"question idx {i} failed {attempts} times: HTTP {r.status_code} {r.text[:200]}")
                if attempts <= 2:
                    print(f"  idx {i}: HTTP {r.status_code} {r.text[:120]!r} -> retry with a new source sample", flush=True)
            if skipped:
                with open(str(OUT) + ".skipped", "a") as sk:
                    sk.write(json.dumps({"idx": i, "qid": q["qid"]}) + "\n")
                print(f"  idx {i}: skipped (prompt over the MC-Shapley cap)", flush=True)
                continue
            res = r.json()
            ids, rel, use = chain.get_scores_batch(SOURCES)
            rec = {"idx": i, "qid": q["qid"], "question": q["question"], "answers": q["answers"],
                   "response": res.get("response"), "correctness": bool(res.get("correctness")),
                   "sampled_sources": res.get("sampled_sources"), "importance_score": res.get("importance_score"),
                   "chain_reliability": dict(zip(ids, rel)), "chain_usefulness": dict(zip(ids, use)),
                   "attempts": attempts, "seconds": round(time.time() - t0, 2)}
        else:
            r = requests.post(f"{URL}/query", json={"query": q["question"]}, timeout=600)
            r.raise_for_status(); resp = r.json()["response"]
            rec = {"idx": i, "qid": q["qid"], "question": q["question"], "answers": q["answers"],
                   "response": resp, "correctness": exact_match(resp, q["answers"]),
                   "seconds": round(time.time() - t0, 2)}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
        if i % (5 if LIMIT else 25) == 0:
            print(f"[{i}/{len(stream)}] correct={rec['correctness']} {rec['seconds']}s")
