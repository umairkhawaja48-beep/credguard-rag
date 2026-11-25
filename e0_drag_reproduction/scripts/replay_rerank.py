"""Replay the dRAG reranker on the authors' logged questions and compare the
selected sources ('ranks') with the authors' own, for several reranker settings.
Needs the six data sources running (ports 8001-8006). No GPU, no LLM, no chain.
Run from /kaggle/working/Reliable-dRAG/drag_llm_service with the venv python:
  /kaggle/working/venv/bin/python replay_rerank.py [N]
"""
import json, sys, yaml, requests, numpy as np
sys.path.insert(0, ".")
from src.retriever.reranker import Reranker

N = int(sys.argv[1]) if len(sys.argv) > 1 else 150
LOG = "/kaggle/working/Reliable-dRAG/result/dRAG_polluted_token_llama32-3B.jsonl"
cfg = yaml.safe_load(open("configs/config.yaml"))
srcs = cfg["data_sources"]
short = lambda s: s.rsplit(".", 1)[-1]          # experiments_...sources_40 -> sources_40
url = {short(s["name"]): s["url"] for s in srcs}
order = [short(s["name"]) for s in srcs]

rr = Reranker(method="hybrid", model_name=cfg["reranker"]["model_name"], device="cpu")
bm25_orig = rr._bm25_scores
zeros = lambda q, t: np.zeros(len(t), dtype=np.float32)

VARIANTS = {   # name: (method, alpha, prior, bm25_on)
 "A repo hybrid a=.3 prior=.1": ("hybrid", .3, .1, True),
 "B dense only":               ("dense",  .0, .0, True),
 "C dense + prior .1":         ("dense",  .0, .1, True),
 "D hybrid, BM25 absent":      ("hybrid", .3, .1, False),
 "E hybrid a=.3 no prior":     ("hybrid", .3, .0, True),
}
hit = {k: 0 for k in VARIANTS}; hitset = {k: 0 for k in VARIANTS}; n = 0
for line in open(LOG):
    if n >= N: break
    r = json.loads(line)
    sampled = {short(s) for s in r["sampled_retrievers"]}
    cands = []
    for name in order:
        if name in sampled:
            res = requests.post(url[name] + "/query", json={"query": r["question"], "k": 3}, timeout=30).json()["results"]
            for x in res:
                cands.append({"id": f"{name}::{x['id']}", "text": x["text"], "score": x["score"],
                              "meta": {**x.get("meta", {}), "source": name}})
    rel = {short(k): v for k, v in r["reliability_scores"].items()}
    gold = [short(s) for s in r["ranks"]]
    for k, (m, a, p, bm) in VARIANTS.items():
        rr.method, rr.hybrid_alpha, rr.orig_score_weight = m, a, p
        rr._bm25_scores = bm25_orig if bm else zeros
        sel = rr.rerank_with_reliability(r["question"], cands, top_k=len(gold),
              reliability_scores=rel, reliability_weight=cfg["retrieval"]["reliability_weight"],
              reliability_meta_key="source")[::-1]
        got = [c["meta"]["source"] for c in sel]
        hit[k] += got == gold; hitset[k] += set(got) == set(gold)
    n += 1
    if n % 25 == 0: print("done", n, flush=True)
print(f"\nquestions replayed: {n} (authors' reliability scores used; top_k={len(gold)})")
print(f"{'variant':32s} exact-order  same-set")
for k in VARIANTS:
    print(f"{k:32s} {hit[k]:4d} ({100*hit[k]/n:5.1f}%)  {hitset[k]:4d} ({100*hitset[k]/n:5.1f}%)")
