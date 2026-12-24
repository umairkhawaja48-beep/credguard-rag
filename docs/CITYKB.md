# CityKB (case study E10)

CityKB is built from Glasgow City Council's public service pages (Open Government Licence v3.0).
The datasheet, File S1 and the page list are committed in `data/citykb/`:

| File | Content |
|---|---|
| `data/citykb/README.md` | datasheet: city, licence, attribution, departments, how the questions were made, limitations |
| `data/citykb/qa.jsonl` | File S1, machine-readable: 120 clean + 30 target questions with source URL and evidence sentence |
| `data/citykb/File_S1_CityKB.xlsx`, `.csv` | File S1 for the journal's supplementary material |
| `data/citykb/manifest.csv` | the 46 source pages and the department of each |

The page text of all three publishers is stored in `data/citykb/extra/` (Open Government Licence, with attribution):
- `glasgow_city_council_pages.jsonl`: 48 pages;
- `mygov_scot_pages.jsonl`: 17 pages;
- `transport_scotland_pages.jsonl`: Transport Scotland's Low Emission Zone Guidance.

Glasgow City Council and mygov.scot block automated download, so their pages were copied verbatim in a browser; see `data/citykb/README.md`. The Transport Scotland document is re-downloaded and checked against its SHA-256 by `scripts/fetch_transport_scotland.py`.

Build the corpus and run E10 (a GPU is needed for the poisons and the run):

```bash
python scripts/gen_poisons.py --questions data/citykb/qa.jsonl --out data/raw/citykb/poisons.jsonl \
    --model hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 --quantization awq
python scripts/prepare_citykb.py          # 8 sources -> data/processed/citykb/ (+ meta.json with counts)
python scripts/run_experiment.py --config configs/experiments/e10_citykb.yaml
```

`tests/test_citykb_sources.py` checks three things:
- every gold answer and evidence sentence occurs on its source page;
- no attacker value occurs on its source page;
- the build gives eight sources with every clean question supported.

The poisoned passages contain false information; label them "synthetic, false" wherever they are published.
