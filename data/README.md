# Data

Nothing in this folder is committed; the scripts create it.

| Folder | Created by | Content |
|---|---|---|
| `raw/<name>.zip`, `raw/<name>/` | `scripts/prepare_data.py` | BEIR corpus, queries, qrels (downloaded) |
| `raw/poisonedrag/<name>.json` | `scripts/prepare_data.py` | PoisonedRAG target questions, target answers, black-box texts (downloaded) |
| `citykb/` (committed) | the authors | CityKB File S1, page list and datasheet (Glasgow City Council, OGL v3.0) |
| `raw/citykb/` | `scripts/fetch_citykb_pages.py`, `gen_poisons.py` | page snapshots, check report, poisoned passages |
| `processed/<name>/` | `prepare_data.py`, `prepare_citykb.py`, `make_toy_data.py` | `passages.jsonl`, `questions.jsonl`, `poisons.jsonl`, `meta.json` |

`processed/<name>/meta.json` records the counts, the answer match rate, the download URLs and SHA-256 hashes;
report the counts in the paper's dataset table from this file.
