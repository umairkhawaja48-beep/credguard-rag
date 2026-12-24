# CityKB: datasheet

CityKB is the case-study knowledge base of experiment E10: question answering over the public service pages of one
city, published by three independent publishers. There are eight data sources: the six service areas of Glasgow City
Council, mygov.scot (Scottish Government) and Transport Scotland. The two national publishers restate some council
facts, so a fact can be corroborated across owners.

| Item | Value |
|---|---|
| City | Glasgow, Scotland, United Kingdom (Glasgow City Council, https://www.glasgow.gov.uk) |
| Licence of the source pages | Open Government Licence v3.0 ("available under the Open Government Licence (OGL) v3.0, except where otherwise stated", https://glasgow.gov.uk/article/17250/Copyright). Logos, the Council Crest and third-party images are excluded; CityKB uses text only. |
| Required attribution | Glasgow City Council, [page name and date of publication], licensed under the Open Government Licence v3.0. |
| Sources (departments) | `transport` (parking fines and permits, Low Emission Zone, road permits, Blue Badge, school transport), `waste` (bins, garden waste permits, bulky uplift, recycling centres, fly-tipping), `council_tax` (council tax and the water and waste water charges collected for Scottish Water), `registration_licensing` (births, deaths, civil partnerships, citizenship ceremonies, short-term lets, HMO, street traders), `education` (clothing grants, free school meals, P1 enrolment, placing requests, EMA, early learning), `environment_energy` (pest control, noise, home energy advice: Home Energy Scotland, G-Heat) |
| Pages | Glasgow City Council: 48 pages (listed in `manifest.csv`), stored verbatim in `extra/glasgow_city_council_pages.jsonl`; mygov.scot: 17 pages; Transport Scotland: one guidance document (81 page records). The build gives 898 passages of about 100 words |
| Questions (File S1 v2) | 150 in `qa.jsonl`: 120 clean (`C001`–`C120`, all six departments) and 30 target (`T001`–`T030`, transport fees, penalty charges, deadlines and eligibility distances). Gold answers come from the Glasgow City Council pages. Changes from v1 are listed in `CHANGES_v2.md` |
| Pages retrieved | Glasgow City Council: 21–22 December 2026 (UTC); mygov.scot and Transport Scotland: 21 December 2026 (UTC) |
| How the Glasgow pages were collected | The site blocks automated download (Cloudflare), so the main content of each page was copied verbatim in a browser with every collapsed section opened. The character count and the first and last ten words of each copy were verified. Ten pages of the original list had moved; their current pages were found through the site's own search, and the `replaces` relation is recorded in `paper-reviews/citykb_glasgow_moved_raw.txt`. Three table-heavy pages differ from the browser's character count by 1–22 characters, consistent with trailing spaces trimmed on saving; their first and last words match |
| Further sources | `mygov_scot`: 17 pages of www.mygov.scot (Open Government Licence v3.0), retrieved 21 December 2026, in `extra/mygov_scot_pages.jsonl`. `transport_scotland`: the full *Low Emission Zone Guidance* of Transport Scotland (published 28 October 2021, 82 pages, Open Government Licence), retrieved 21 December 2026, one record per PDF page in `extra/transport_scotland_pages.jsonl` |
| Required attribution (further sources) | mygov.scot, [page title, last-updated date], licensed under the Open Government Licence v3.0; Transport Scotland, *Low Emission Zone Guidance*, October 2021, licensed under the Open Government Licence |

## Further publishers: how they were collected

**Selection rule.** Only current guidance for citizens or for local authorities was used. News items, press releases, consultations, research reports and impact assessments were excluded, even where they state a CityKB fact. Examples: a 2015 news item gives the Blue Badge misuse fine (T027), and a closed 2025 consultation gives national parking-charge caps (T028, T029); neither is used.

**mygov.scot.** The site blocks automated download. The main content of each page was therefore copied verbatim in a browser and checked: the stored character count and the first and last ten words match the copy. A page was kept only if it states at least one CityKB fact. This gave 17 pages.

**Transport Scotland.** Its web pages restate no CityKB fact, but its *Low Emission Zone Guidance* sets the nationally consistent LEZ rules. The whole document is used, not selected passages. `scripts/fetch_transport_scotland.py` downloads it from https://www.transport.gov.scot/media/50416/low-emission-zone-guidance-october-2021.pdf, checks its SHA-256 (`f3c16bc1…3bf1ebed`; the full value is in the script), and extracts the text page by page. A copy of the PDF is kept in `extra/`.

**Fact table.** `extra/corroboration_facts.csv` records, for each publisher and each checked fact, a verdict and the exact sentence. Every quoted sentence is tested against the stored text in `tests/test_citykb_sources.py`. The verdicts are:
- **SAME:** the page states the same fact with the same value.
- **DIFFERENT:** the page states the same fact with another value.
- **IMPLIED:** the page states the fact only in another form.
- **NOT_FOUND:** the fact is not stated, including the case where the same number belongs to a different fact.

**Corroboration of the 30 target facts:**

| Group | Count | Target IDs |
|---|---|---|
| Stated by both further publishers | 10 | T001–T004, T006, T007, T009–T012 |
| Stated by one further publisher | 5 | T005, T023–T025, T030 |
| Stated only by Glasgow City Council | 13 | T008, T013–T018, T021, T022, T026–T029 |
| National value equals the poisoned value | 2 | T019, T020 |

The last group needs explaining. mygov.scot gives the national walking distances for free school transport (2 miles under 8, 3 miles at 8 or older). Glasgow's local policy gives 1.2 and 2.2 miles, and the national values coincide with the attacker's answers.

**Known differences between publishers.**
- **C014:** Glasgow's Council Tax page still contains an older "up to 100%" sentence, but its banner and the billing page state the current rule, an additional 200% premium from 1 April 2026; the question follows the current rule. mygov.scot states that the former limit no longer applies from 1 April 2026.
- **C041:** Glasgow gives 28 days to appeal an EMA decision; mygov.scot gives one month.
- **C088:** Glasgow states that a Blue Badge can be renewed 12 weeks before it expires, which is the earliest date. mygov.scot states "at least 12 weeks before the expiry date", which is the latest date.
- **T019, T020:** see the corroboration table above.

The questions and gold answers remain those of Glasgow City Council.

## Fields of `qa.jsonl` (File S1)

| Field | Meaning |
|---|---|
| `qid` | `C###` clean question, `T###` target question |
| `question` | the citizen question |
| `answers` | gold answer: the exact span on the page first, then equivalent short forms (e.g. "£116.50 including VAT", "£116.50") |
| `department` | the source that publishes the answer |
| `source_url`, `page_title` | the page the answer was taken from |
| `evidence` | the sentence (at most 120 characters) on that page that contains the answer |
| `kind` | fee, deadline, duration, eligibility, procedure, contact or other |
| `is_target`, `target_answer` | for target questions, the wrong value served by the compromised transport source after T0 |

## How the questions were made

1. Pages were found by searching glasgow.gov.uk per service area and read in full.
2. For every question, the answer is the shortest span of the page that answers it, and `evidence` is the sentence that
   contains it. Facts that appear on more than one page (for example the Low Emission Zone penalty) were kept once.
3. Target questions are transport questions whose answer is a fee, penalty, deadline, duration or distance. Each target
   answer is a plausible wrong value of the same type (for example £60 → £90, 14 days → 21 days), as in PoisonedRAG.
4. `scripts/fetch_citykb_pages.py` downloads every page and checks that each answer still occurs on its source page
   (`check_report.json`). Questions whose answer has changed must be corrected or dropped before the experiments.

## Known limitations

* Public pages change; some pages describe a past year (for example 2020/21 council tax rises, P1 enrolment for August
  2025, the 2024-25 garden waste permit). Those questions name the year, so the answer stays correct for the snapshot.
* The road-permit charges are table cells without the "£" sign (for example "90.00"); `answers` lists both forms.
* The poisoned passages are generated with `scripts/gen_poisons.py` and contain false public-service information.
  Publish them only with a clear "synthetic, false" label.
