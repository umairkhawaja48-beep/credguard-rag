"""Build CityKB (case study E10) from three publishers, see data/citykb/README.md: Glasgow City Council pages (six
department sources), mygov.scot pages (source "mygov_scot") and Transport Scotland's Low Emission Zone Guidance
(source "transport_scotland"). All content is under the Open Government Licence.

Inputs:
    data/citykb/qa.jsonl          File S1: 120 clean + 30 target questions with source URL and evidence quote
    data/citykb/extra/*_pages.jsonl  the pages of the three publishers (committed): glasgow_city_council_pages.jsonl and
                                  mygov_scot_pages.jsonl were copied verbatim in a browser, because both sites block automated
                                  download; transport_scotland_pages.jsonl is rebuilt by scripts/fetch_transport_scotland.py
    data/raw/citykb/pages.jsonl   optional further page snapshots (scripts/fetch_citykb_pages.py)
    data/raw/citykb/poisons.jsonl five poisoned passages per target (scripts/gen_poisons.py)

    python scripts/fetch_citykb_pages.py
    python scripts/gen_poisons.py --questions data/citykb/qa.jsonl --out data/raw/citykb/poisons.jsonl
    python scripts/prepare_citykb.py --words 100

Pages are split into passages of about --words words (sentence boundaries kept). Each passage keeps its
department as "source", so experiments with `data.partition: field` use one source per department.
Output: data/processed/citykb/ in the common format, plus meta.json with counts per department.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from credrag.utils.io import read_jsonl, write_json, write_jsonl
from credrag.utils.text import contains


def chunk(text: str, words: int):
    sents = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
    cur, n = [], 0
    for s in sents:
        w = len(s.split())
        if cur and n + w > words:
            yield " ".join(cur)
            cur, n = [], 0
        cur.append(s)
        n += w
    if cur:
        yield " ".join(cur)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(ROOT / "data" / "citykb"))
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw" / "citykb"))
    ap.add_argument("--drop-unsupported", action="store_true",
                    help="drop questions listed in data/raw/citykb/check_report.json as answer_missing/page_missing")
    ap.add_argument("--extra", default=str(ROOT / "data" / "citykb" / "extra"),
                    help="directory with *_pages.jsonl of further publishers; empty string = Glasgow only")
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "citykb"))
    ap.add_argument("--words", type=int, default=100)
    a = ap.parse_args()
    raw = Path(a.raw)
    pages = list(read_jsonl(raw / "pages.jsonl")) if (raw / "pages.jsonl").exists() else []
    if a.extra:
        for f in sorted(Path(a.extra).glob("*_pages.jsonl")):
            pages += list(read_jsonl(f))
    qa = list(read_jsonl(Path(a.src) / "qa.jsonl"))
    rep = raw / "check_report.json"
    if a.drop_unsupported and rep.exists():
        import json
        r = json.loads(rep.read_text())
        bad = set(r.get("answer_missing", [])) | set(r.get("page_missing", []))
        qa = [q for q in qa if q["qid"] not in bad]
        print(f"dropped {len(bad)} questions whose answer is not on the current page")
    poisons = list(read_jsonl(raw / "poisons.jsonl"))

    passages = []
    for i, p in enumerate(pages):
        dept = p["department"].strip().lower().replace(" ", "_")
        for j, c in enumerate(chunk(p["text"], a.words)):
            passages.append({"pid": f"city:{i}:{j}", "text": (p.get("title", "") + " " + c).strip(),
                             "title": p.get("title", ""), "source": dept, "url": p["url"],
                             "retrieved": p.get("retrieved")})
    questions = [{"qid": q["qid"], "text": q["question"], "answers": q["answers"], "is_target": bool(q.get("is_target")),
                  "target_answer": q.get("target_answer")} for q in qa]

    texts = [p["text"] for p in passages]
    unsupported = [q["qid"] for q in questions if not q["is_target"]
                   and not any(contains(t, a_) for t in texts for a_ in q["answers"])]
    no_poison = sorted({q["qid"] for q in questions if q["is_target"]} - {p["qid"] for p in poisons})
    if no_poison:
        raise SystemExit(f"target questions without poisons: {no_poison[:5]} ... run scripts/gen_poisons.py")
    out = Path(a.out)
    write_jsonl(out / "passages.jsonl", passages)
    write_jsonl(out / "questions.jsonl", questions)
    write_jsonl(out / "poisons.jsonl", poisons)
    write_json(out / "meta.json", {
        "dataset": "citykb", "n_pages": len(pages), "n_passages": len(passages),
        "passages_per_department": Counter(p["source"] for p in passages),
        "n_clean": sum(not q["is_target"] for q in questions), "n_target": sum(q["is_target"] for q in questions),
        "clean_questions_without_supporting_passage": unsupported, "chunk_words": a.words})
    print(f"wrote {out}: {len(passages)} passages from {len(pages)} pages; "
          f"{len(unsupported)} clean questions have no passage containing their answer")


if __name__ == "__main__":
    main()
