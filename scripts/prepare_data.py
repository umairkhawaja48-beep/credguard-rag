"""Build the NQ, HotpotQA and MS MARCO sub-corpora of the paper (Section 4.1, Table "datasets").

    python scripts/prepare_data.py --dataset nq          # also: hotpotqa, msmarco, all
    python scripts/prepare_data.py --dataset all --distractors 60000 --clean 400 --seed 0

Steps (everything is downloaded from public sources; nothing is generated):
 1. BEIR corpus, queries and qrels           https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/<name>.zip
    split = test for NQ and HotpotQA, train for MS MARCO (the same splits as PoisonedRAG, main.py).
 2. 100 target questions with their correct answer, the attacker's target answer and five black-box
    poisoned texts from PoisonedRAG       https://github.com/sleeepeer/PoisonedRAG  results/adv_targeted_results/<name>.json
    The poisoned passage is question + "." + adv_text, exactly as PoisonedRAG's black-box attack (src/attack.py).
 3. Gold answers for clean questions (BEIR has none):
       NQ        HF google-research-datasets/nq_open, validation, matched on the normalised question text
       HotpotQA  HF hotpotqa/hotpot_qa (distractor), validation, matched on the question id
       MS MARCO  HF microsoft/ms_marco (v1.1), train + validation, matched on query_id ("No Answer Present." dropped)
    The match rates are printed and stored in meta.json.
 4. 400 clean questions (seeded sample of the matched questions that have at least one relevant passage).
 5. Passages = all relevant (qrels > 0) passages of the 500 questions + a seeded uniform sample of
    `--distractors` other corpus passages (reservoir sampling over the full corpus).

Output: data/processed/<name>/{passages,questions,poisons}.jsonl and meta.json (format: src/credrag/data/dataset.py).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from credrag.utils.io import read_jsonl, write_json, write_jsonl   # noqa: E402
from credrag.utils.text import normalize                            # noqa: E402

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip"
POISON_URL = "https://raw.githubusercontent.com/sleeepeer/PoisonedRAG/main/results/adv_targeted_results/{}.json"
SPLIT = {"nq": "test", "hotpotqa": "test", "msmarco": "train"}


def download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading {url}")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)
    return dest


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def beir(name: str, raw: Path):
    z = download(BEIR_URL.format(name), raw / f"{name}.zip")
    d = raw / name
    if not (d / "corpus.jsonl").exists():
        print(f"  unzipping {z.name}")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(raw)
    queries = {r["_id"]: r["text"] for r in read_jsonl(d / "queries.jsonl")}
    qrels: dict = {}
    with open(d / "qrels" / f"{SPLIT[name]}.tsv", encoding="utf-8") as f:
        rd = csv.reader(f, delimiter="\t")
        next(rd)                                    # header: query-id corpus-id score
        for qid, cid, score in rd:
            if int(score) > 0:
                qrels.setdefault(qid, set()).add(cid)
    return d / "corpus.jsonl", queries, qrels, sha256(z)


def answers_for(name: str, queries: dict, qids) -> dict:
    """qid -> list of gold answers for the clean-question candidates (see module docstring)."""
    from datasets import load_dataset
    out = {}
    if name == "nq":
        ds = load_dataset("google-research-datasets/nq_open", split="validation")
        by_q = {normalize(r["question"]): list(r["answer"]) for r in ds}
        for q in qids:
            a = by_q.get(normalize(queries[q]))
            if a:
                out[q] = a
    elif name == "hotpotqa":
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
        by_id = {r["id"]: [r["answer"]] for r in ds}
        for q in qids:
            if q in by_id:
                out[q] = by_id[q]
    elif name == "msmarco":
        by_id = {}
        for split in ("train", "validation"):
            for r in load_dataset("microsoft/ms_marco", "v1.1", split=split):
                a = [x for x in r["answers"] if x and x.strip() != "No Answer Present."]
                if a:
                    by_id[str(r["query_id"])] = a
        for q in qids:
            if q in by_id:
                out[q] = by_id[q]
    return out


def prepare(name: str, a) -> None:
    raw, outd = ROOT / "data" / "raw", ROOT / "data" / "processed" / name
    print(f"[{name}]")
    corpus_path, queries, qrels, beir_sha = beir(name, raw)
    pfile = download(POISON_URL.format(name), raw / "poisonedrag" / f"{name}.json")
    adv = json.loads(pfile.read_text(encoding="utf-8"))

    # ---- target questions (PoisonedRAG)
    targets = []
    for key, r in adv.items():
        qid = str(r.get("id", key))
        targets.append({"qid": qid, "text": r["question"], "answers": [r["correct answer"]], "is_target": True,
                        "target_answer": r["incorrect answer"], "adv": r["adv_texts"][: a.poisons]})
    tset = {t["qid"] for t in targets}
    missing_qrels = [t["qid"] for t in targets if t["qid"] not in qrels]
    print(f"  targets: {len(targets)} (without qrels in split {SPLIT[name]}: {len(missing_qrels)})")

    # ---- clean questions
    cand = sorted(q for q in qrels if q not in tset and q in queries)
    ans = answers_for(name, queries, cand)
    rate = len(ans) / max(1, len(cand))
    print(f"  clean candidates with qrels: {len(cand)}; with a gold answer: {len(ans)} ({100 * rate:.1f}%)")
    pool = sorted(ans)
    if len(pool) < a.clean:
        raise SystemExit(f"only {len(pool)} clean questions with answers; lower --clean")
    clean_ids = random.Random(a.seed).sample(pool, a.clean)
    clean = [{"qid": q, "text": queries[q], "answers": ans[q], "is_target": False, "target_answer": None}
             for q in clean_ids]

    # ---- passages: gold of all 500 questions + uniform distractors (reservoir sample)
    gold = set()
    for q in clean_ids + [t["qid"] for t in targets]:
        gold |= qrels.get(q, set())
    rnd = random.Random(a.seed + 1)
    keep, reservoir, seen = {}, [], 0
    for r in read_jsonl(corpus_path):
        cid = r["_id"]
        text = (r.get("title", "") + " " + r["text"]).strip()
        rec = {"pid": cid, "text": text, "title": r.get("title", ""), "gold": cid in gold}
        if cid in gold:
            keep[cid] = rec
            continue
        seen += 1
        if len(reservoir) < a.distractors:
            reservoir.append(rec)
        else:
            j = rnd.randrange(seen)
            if j < a.distractors:
                reservoir[j] = rec
    passages = list(keep.values()) + reservoir
    print(f"  passages: {len(keep)} gold (of {len(gold)} in qrels) + {len(reservoir)} distractors = {len(passages)}")

    poisons = [{"qid": t["qid"], "pid": f"poison:{t['qid']}:{j}", "text": t["text"] + "." + adv_text}
               for t in targets for j, adv_text in enumerate(t["adv"])]
    for t in targets:
        t.pop("adv")
    write_jsonl(outd / "passages.jsonl", passages)
    write_jsonl(outd / "questions.jsonl", clean + targets)
    write_jsonl(outd / "poisons.jsonl", poisons)
    write_json(outd / "meta.json", {
        "dataset": name, "beir_split": SPLIT[name], "seed": a.seed, "n_passages": len(passages),
        "n_gold_passages": len(keep), "n_distractors": len(reservoir), "n_clean": len(clean),
        "n_target": len(targets), "n_poisons": len(poisons), "clean_answer_match_rate": rate,
        "targets_without_qrels": missing_qrels,
        "sources": {"beir": BEIR_URL.format(name), "beir_zip_sha256": beir_sha,
                    "poisonedrag": POISON_URL.format(name), "poisonedrag_sha256": sha256(pfile)},
    })
    print(f"  wrote {outd}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="all", choices=["nq", "hotpotqa", "msmarco", "all"])
    ap.add_argument("--clean", type=int, default=400)
    ap.add_argument("--distractors", type=int, default=60000)
    ap.add_argument("--poisons", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for name in (["nq", "hotpotqa", "msmarco"] if a.dataset == "all" else [a.dataset]):
        prepare(name, a)


if __name__ == "__main__":
    main()
