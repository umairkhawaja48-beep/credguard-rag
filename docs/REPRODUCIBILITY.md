# Reproducibility checklist

What is fixed, what is random, and what was verified where.

## Fixed

* Corpus split into sources: `data.partition_seed` = 0 (independent of the run seed).
* Dataset construction: `prepare_data.py --seed 0`; URLs and SHA-256 of every download in `meta.json`.
* Generator decoding: greedy (temperature 0), `max_tokens` 32, vLLM seed = run seed.
* Contract compiler: solc 0.8.24 (solc-js from npm), optimizer 200 runs, EVM cancun; Hardhat 2.22.17;
  OpenZeppelin 5.1.0 (`contracts/package-lock.json` pins every dependency).

## Random, controlled by the run seed (42, 43, 44)

* order of the query stream (`data/stream.py`);
* source sampling (one NumPy generator);
* feedback coin for φ < 1 (a second, independent generator).

## Verification status of each part

| Part | How it was checked | Where |
|---|---|---|
| Reputation, CUSUM, Proposition 1, Merkle, gate | unit tests against float reference and closed forms | `tests/test_credguard_math.py` |
| Metrics (ASR, DW, TTD, FRR) | unit tests and `check_consistency.py` on every run | `tests/test_data_and_metrics.py` |
| All systems × all attacks | end-to-end runs on synthetic data (CPU) | `tests/test_end_to_end.py` |
| Contract = simulator | 60 random batches, every state field after every batch; full on-chain toy run | `contracts/test`, `tests/test_scripts_and_chain.py` |
| Python leaf hash = Solidity leaf hash | direct comparison through the node | `tests/test_scripts_and_chain.py` |
| GPU components (Contriever, bge reranker, vLLM, RoBERTa span model) | not testable without a GPU; run the 1-run pilot first | `run_experiment.py --only ...` |
| BEIR / Hugging Face / PoisonedRAG downloads | PoisonedRAG file format checked; the full download must run with internet | `prepare_data.py` prints match rates |

## Before numbers go into the paper

1. `python scripts/check_consistency.py --tex <manuscript.tex>` prints 0 problems and 0 placeholders.
2. Tables come from `scripts/make_tables.py`, figures from `scripts/make_figures.py`, never typed by hand.
3. `results/versions.txt` holds `pip freeze`, `node -v`, `nvidia-smi`, and the git commit of this repository.
4. Keep `results/` (all `queries.jsonl` files): they are the per-seed results promised in the Data Availability Statement.
