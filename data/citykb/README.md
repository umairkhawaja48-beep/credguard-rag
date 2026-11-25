# CityKB: datasheet

CityKB is the case-study knowledge base of experiment E10: question answering over the public service pages of one
city government, with one data source per service area.

| Item | Value |
|---|---|
| City | Glasgow, Scotland, United Kingdom (Glasgow City Council, https://www.glasgow.gov.uk) |
| Licence of the source pages | Open Government Licence v3.0 ("available under the Open Government Licence (OGL) v3.0, except where otherwise stated", https://glasgow.gov.uk/article/17250/Copyright). Logos, the Council Crest and third-party images are excluded; CityKB uses text only. |
| Required attribution | Glasgow City Council, [page name and date of publication], licensed under the Open Government Licence v3.0. |
| Sources (departments) | `transport` (parking fines and permits, Low Emission Zone, road permits, Blue Badge, school transport), `waste` (bins, garden waste permits, bulky uplift, recycling centres, fly-tipping), `council_tax` (council tax and the water and waste water charges collected for Scottish Water), `registration_licensing` (births, deaths, civil partnerships, citizenship ceremonies, short-term lets, HMO, street traders), `education` (clothing grants, free school meals, P1 enrolment, placing requests, EMA, early learning), `environment_energy` (pest control, noise, home energy advice: Home Energy Scotland, G-Heat) |
| Pages | 46 pages listed in `manifest.csv` |
| Questions (File S1) | 150 in `qa.jsonl`: 120 clean (`C001`–`C120`, all six departments) and 30 target (`T001`–`T030`, transport fees, penalty charges, deadlines and eligibility distances) |
| Facts collected | 23 November 2026 (UTC) |
| Page snapshots | made by `scripts/fetch_citykb_pages.py`; the snapshot date is the "accessed on" date to report |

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
