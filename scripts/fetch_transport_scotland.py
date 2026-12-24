"""CityKB source "transport_scotland": the full text of Transport Scotland's Low Emission Zone Guidance (October 2021).

The document is national guidance for local authorities and sets the nationally consistent LEZ rules (emission
standards, exemptions, penalty charges, charge certificates, representations). The whole document is used, one record
per PDF page, so that no passage is selected by hand. Content is published under the Open Government Licence.

    python scripts/fetch_transport_scotland.py            # download (or reuse the committed copy) and extract

Publication page: https://www.transport.gov.scot/publication/low-emission-zone-guidance/
Output: data/citykb/extra/transport_scotland_pages.jsonl  {"url", "department", "publisher", "title", "page",
        "text", "retrieved", "last_updated", "licence", "sha256"}
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from credrag.utils.io import write_jsonl

URL = "https://www.transport.gov.scot/media/50416/low-emission-zone-guidance-october-2021.pdf"
SHA256 = "f3c16bc1832b9cc14816ea8074151816f361d3509fba397a23af4c4e3bf1ebed"
UA = "Mozilla/5.0 (compatible; CityKB-academic-research-crawler/1.0)"
TITLE = "Low Emission Zone Guidance"
HEADER = re.compile(r"^\s*Low Emission Zone Guidance\s+Transport Scotland\s+\d+\s*")
LEADERS = re.compile(r"\.{5,}\s*\d*")


def clean(page_text: str) -> str:
    t = " ".join((page_text or "").split())
    t = HEADER.sub("", t)
    return " ".join(LEADERS.sub(" ", t).split())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(ROOT / "data" / "citykb" / "extra"))
    ap.add_argument("--retrieved", default=None, help="retrieval date to record (default: today, UTC)")
    a = ap.parse_args()
    d = Path(a.dir)
    pdf = d / Path(URL).name
    if not pdf.exists():
        req = urllib.request.Request(URL, headers={"User-Agent": UA})
        pdf.write_bytes(urllib.request.urlopen(req, timeout=120).read())
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"checksum mismatch: {digest} (expected {SHA256}); the published document has changed")
    from pypdf import PdfReader
    reader = PdfReader(str(pdf))
    retrieved = a.retrieved or dt.datetime.now(dt.timezone.utc).date().isoformat()
    rows = []
    for i, page in enumerate(reader.pages, 1):
        text = clean(page.extract_text())
        if text:
            rows.append({"url": f"{URL}#page={i}", "department": "transport_scotland", "publisher": "Transport Scotland",
                         "title": f"{TITLE}, page {i}", "page": i, "text": text, "retrieved": retrieved,
                         "last_updated": "published 28 Oct 2021", "licence": "Open Government Licence", "sha256": digest})
    write_jsonl(d / "transport_scotland_pages.jsonl", rows)
    print(f"wrote {len(rows)} page records ({sum(len(r['text']) for r in rows)} characters) from {pdf.name}")


if __name__ == "__main__":
    main()
