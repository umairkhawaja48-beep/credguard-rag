"""CityKB (data/citykb): the three publishers' pages, the questions against those pages, and the eight-source build."""
import csv
import json
import subprocess
import sys

from tests.conftest import ROOT

from credrag.utils.text import contains

CITY = ROOT / "data" / "citykb"
EXTRA = CITY / "extra"
DEPTS = {"transport", "waste", "council_tax", "registration_licensing", "education", "environment_energy"}


def _jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def _pages():
    out = {}
    for f in ("glasgow_city_council_pages.jsonl", "mygov_scot_pages.jsonl", "transport_scotland_pages.jsonl"):
        out.update({r["url"]: r for r in _jsonl(EXTRA / f)})
    return out


def test_publishers_are_complete_and_licensed():
    gcc = _jsonl(EXTRA / "glasgow_city_council_pages.jsonl")
    mygov = _jsonl(EXTRA / "mygov_scot_pages.jsonl")
    ts = _jsonl(EXTRA / "transport_scotland_pages.jsonl")
    assert len(gcc) == 48 and {r["department"] for r in gcc} == DEPTS
    assert all(r["url"].startswith("https://www.glasgow.gov.uk/") and r["text"] and "v3.0" in r["licence"] for r in gcc)
    assert len(mygov) == 17 and {r["department"] for r in mygov} == {"mygov_scot"}
    assert {r["department"] for r in ts} == {"transport_scotland"} and len(ts) >= 80 and len({r["sha256"] for r in ts}) == 1
    manifest = list(csv.DictReader(open(CITY / "manifest.csv", encoding="utf-8")))
    assert {m["url"] for m in manifest} == {r["url"] for r in gcc}


def test_every_question_is_answered_by_its_source_page():
    pages = _pages()
    qa = _jsonl(CITY / "qa.jsonl")
    assert sum(not q["is_target"] for q in qa) == 120 and sum(q["is_target"] for q in qa) == 30
    for q in qa:
        text = pages[q["source_url"]]["text"]
        assert contains(text, q["answers"][0]), q["qid"]
        assert q["evidence"] in text, q["qid"]
        if q["is_target"]:
            assert not contains(text, q["target_answer"]), q["qid"]


def test_every_quoted_fact_occurs_in_the_stored_text():
    pages = _pages()
    qids = {q["qid"] for q in _jsonl(CITY / "qa.jsonl")}
    rows = list(csv.DictReader(open(EXTRA / "corroboration_facts.csv", encoding="utf-8")))
    assert rows and all(r["qid"] in qids for r in rows)
    for r in rows:
        assert r["verdict"] in {"SAME", "DIFFERENT", "IMPLIED", "NOT_FOUND"}
        if r["verdict"] != "NOT_FOUND":
            assert r["verbatim_sentence"] in pages[r["location"]]["text"], (r["qid"], r["publisher"])


def test_prepare_citykb_builds_eight_sources_with_every_answer_supported(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    with open(raw / "poisons.jsonl", "w", encoding="utf-8") as f:
        for q in _jsonl(CITY / "qa.jsonl"):
            if q["is_target"]:
                f.write(json.dumps({"qid": q["qid"], "pid": f"poison:{q['qid']}:0", "text": q["target_answer"]}) + "\n")
    out = tmp_path / "out"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_citykb.py"), "--raw", str(raw), "--out", str(out)],
                   check=True, capture_output=True)
    meta = json.loads((out / "meta.json").read_text())
    assert set(meta["passages_per_department"]) == DEPTS | {"mygov_scot", "transport_scotland"}
    assert meta["clean_questions_without_supporting_passage"] == []
