# CityKB (case study E10)

CityKB is built from Glasgow City Council's public service pages (Open Government Licence v3.0).
The datasheet, File S1 and the page list are committed in `data/citykb/`:

| File | Content |
|---|---|
| `data/citykb/README.md` | datasheet: city, licence, attribution, departments, how the questions were made, limitations |
| `data/citykb/qa.jsonl` | File S1, machine-readable: 120 clean + 30 target questions with source URL and evidence sentence |
| `data/citykb/File_S1_CityKB.xlsx`, `.csv` | File S1 for the journal's supplementary material |
| `data/citykb/manifest.csv` | the 46 source pages and the department of each |

Build the corpus (needs internet; the page text is not redistributed in this repository):

```bash
python scripts/fetch_citykb_pages.py      # snapshots -> data/raw/citykb/, checks every answer against its page
python scripts/gen_poisons.py --questions data/citykb/qa.jsonl --out data/raw/citykb/poisons.jsonl \
    --model hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 --quantization awq
python scripts/prepare_citykb.py --drop-unsupported   # -> data/processed/citykb/ (+ meta.json with counts)
python scripts/run_experiment.py --config configs/experiments/e10_citykb.yaml
```

`fetch_citykb_pages.py` prints how many of the 150 answers were found on the current pages. If an answer has
changed since collection, correct that question in `qa.jsonl` (new answer and evidence from the page) rather than
silently dropping it, so the paper can still report 120/30. The poisoned passages contain false information; label them
"synthetic, false" wherever they are published.
