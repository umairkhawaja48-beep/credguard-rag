"""Download the CityKB source pages listed in data/citykb/manifest.csv and check File S1 (data/citykb/qa.jsonl)
against them.

    python scripts/fetch_citykb_pages.py                 # download (polite: robots.txt, 2 s between requests)
    python scripts/fetch_citykb_pages.py --check-only    # re-check qa.jsonl against the saved pages

data/citykb/manifest.csv columns: url, department (official glasgow.gov.uk pages; content under OGL v3.0)

Outputs in data/raw/citykb/ (not committed: the snapshot date is the "accessed on" date of the paper):
    html/<sha1(url)>.html   raw snapshot of every page (keep it: it documents what was retrieved and when)
    pages.jsonl             {"url", "department", "title", "text", "retrieved", "html_sha256"}  (input of prepare_citykb.py)
    check_report.json       for every question of qa.jsonl: is its answer (and its evidence quote) present in the
                            text of its source page today? Pages change; questions whose answer disappeared must be
                            fixed or dropped before the corpus is built.
Text extraction keeps the main content (<main>, else <article>, else <body>) and drops navigation, header, footer,
scripts, forms and cookie banners.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import re
import sys
import time
import urllib.robotparser
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from credrag.utils.io import read_jsonl, write_json, write_jsonl   # noqa: E402
from credrag.utils.text import contains, normalize                  # noqa: E402

UA = "Mozilla/5.0 (compatible; CityKB-academic-research-crawler/1.0)"
DROP = ["script", "style", "noscript", "nav", "header", "footer", "form", "aside", "svg", "button", "iframe"]


def extract(html: str) -> tuple[str, str]:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    title = (soup.title.get_text(" ", strip=True) if soup.title else "").split("|")[0].strip()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    for tag in root.find_all(DROP):
        tag.decompose()
    for tag in root.find_all(attrs={"class": re.compile(r"cookie|breadcrumb|skip|share|feedback", re.I)}):
        tag.decompose()
    blocks = []
    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "td", "th", "dt", "dd"]):
        t = " ".join(el.get_text(" ", strip=True).split())
        if t and (not blocks or t != blocks[-1]):
            blocks.append(t)
    text = "\n".join(blocks) if blocks else " ".join(root.get_text(" ", strip=True).split())
    return title, text


def fetch(rows, raw: Path, delay: float):
    import requests
    s = requests.Session()
    s.headers["User-Agent"] = UA
    robots = {}
    out, today = [], dt.date.today().isoformat()
    (raw / "html").mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(rows, 1):
        url = r["url"].strip()
        host = f"{urlparse(url).scheme}://{urlparse(url).netloc}"
        if host not in robots:
            rp = urllib.robotparser.RobotFileParser(host + "/robots.txt")
            try:
                rp.read()
            except Exception:
                rp = None
            robots[host] = rp
        if robots[host] is not None and not robots[host].can_fetch(UA, url):
            print(f"  [{i}/{len(rows)}] robots.txt disallows {url}; skipped")
            continue
        try:
            resp = s.get(url, timeout=30)
            resp.raise_for_status()
        except Exception as e:
            print(f"  [{i}/{len(rows)}] FAILED {url}: {e}")
            continue
        html = resp.text
        (raw / "html" / (hashlib.sha1(url.encode()).hexdigest() + ".html")).write_text(html, encoding="utf-8")
        title, text = extract(html)
        out.append({"url": url, "department": r["department"].strip(), "title": title, "text": text,
                    "retrieved": today, "html_sha256": hashlib.sha256(html.encode()).hexdigest()})
        print(f"  [{i}/{len(rows)}] {len(text.split()):5d} words  {url}")
        time.sleep(delay)
    return out


def squash(s: str) -> str:
    return " ".join((s or "").replace("’", "'").replace(" ", " ").split()).lower()


def check(raw: Path, src: Path) -> dict:
    pages = {p["url"]: p for p in read_jsonl(raw / "pages.jsonl")}
    rep = {"ok": [], "answer_missing": [], "quote_missing_only": [], "page_missing": []}
    for q in read_jsonl(src / "qa.jsonl"):
        p = pages.get(q["source_url"])
        if p is None:
            rep["page_missing"].append(q["qid"])
            continue
        ans_ok = any(contains(p["text"], a) for a in q["answers"])
        quote_ok = squash(q.get("evidence", "")) in squash(p["text"]) if q.get("evidence") else True
        if not ans_ok:
            rep["answer_missing"].append(q["qid"])
        elif not quote_ok:
            rep["quote_missing_only"].append(q["qid"])
        else:
            rep["ok"].append(q["qid"])
    rep["summary"] = {k: len(v) for k, v in rep.items() if isinstance(v, list)}
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(ROOT / "data" / "citykb"), help="manifest.csv and qa.jsonl (File S1)")
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw" / "citykb"), help="where snapshots are written")
    ap.add_argument("--delay", type=float, default=2.0)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    raw, src = Path(a.raw), Path(a.src)
    raw.mkdir(parents=True, exist_ok=True)
    if not a.check_only:
        with open(src / "manifest.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        pages = fetch(rows, raw, a.delay)
        write_jsonl(raw / "pages.jsonl", pages)
        print(f"saved {len(pages)} of {len(rows)} pages -> {raw / 'pages.jsonl'}")
    if (src / "qa.jsonl").exists():
        rep = check(raw, src)
        write_json(raw / "check_report.json", rep)
        print("File S1 check:", rep["summary"])
        if rep["answer_missing"] or rep["page_missing"]:
            print("  fix or drop these questions before building:", rep["answer_missing"] + rep["page_missing"])


if __name__ == "__main__":
    main()
