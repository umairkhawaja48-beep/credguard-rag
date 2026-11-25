# CredGuard-RAG

Code for the paper **"Source Reputation Attacks and Defenses for Blockchain-Based Retrieval-Augmented Generation
in Smart-City Knowledge Services"** (H. M. Bilal, U. Tariq, M. Aneeq, M. Anwaar; submitted to *AI*, MDPI).

The repository contains:

* **CredAttack** (A1 to A5): five attacks on the trust and reputation scores of blockchain-based RAG, each using
  only actions the protocol allows (reputation farming, content substitution, Sybil flooding, endorsement
  laundering, coordinated consistency evasion), plus the adaptive adversary of E7.
* **CredGuard** (M1 to M5): Merkle content commitment, bounded and decaying Beta reputation, probation and stake,
  multi-owner corroboration gate, and CUSUM change detection with revocation and slashing.
* The **six baselines** of the paper: vanilla RAG, dRAG, the TrustRAG-chain ranking rule, a DeRAG-style
  consistency gate, RobustRAG and TrustRAG-text.
* The **smart contract** `CredGuardRegistry.sol` (Solidity 0.8.24) that holds CredGuard's state on chain, with
  tests that prove the contract and the Python simulator compute identical values.
* **Experiment configurations E0 to E10**, scripts that build the datasets, and scripts that turn run outputs
  into the paper's LaTeX tables and figures.

## Repository layout

```
credguard-rag/
├── configs/
│   ├── default.yaml                 # all default parameters (paper Table "params")
│   └── experiments/                 # one file per experiment: e1 ... e10, toy
├── src/credrag/                     # Python package
│   ├── types.py, config.py, world.py, runner.py
│   ├── data/                        # dataset loader, query stream, sources, synthetic toy data
│   ├── retrieval/                   # Contriever + bge reranker (GPU), TF-IDF (CPU, toy only)
│   ├── llm/                         # vLLM / Transformers generators, RoBERTa-SQuAD2 span model, mock (toy)
│   ├── credguard/                   # M1-M5 maths in contract-identical fixed point (SCALE = 10,000)
│   ├── systems/                     # vanilla, drag, trustrag_chain, derag_gate, robustrag, trustrag_text, credguard
│   ├── attacks/                     # A1-A5 and the adaptive adversary
│   ├── chain/                       # web3 client for the contract (on-chain mode)
│   └── eval/                        # contribution f(d), metrics, paired bootstrap
├── contracts/                       # Hardhat project: CredGuardRegistry.sol, tests, deploy and gas scripts
├── scripts/                         # data preparation, experiment runner, tables, figures, checks
├── e0_drag_reproduction/            # E0: reproduction of dRAG with the authors' own code
├── tests/                           # pytest suite (unit, end-to-end, chain parity)
├── docs/                            # design notes, Kaggle guide, reproducibility, CityKB schema
└── data/                            # created by the scripts (see data/README.md)
```

## Installation

Python 3.10 or newer, and Node.js 22 for the contract.

```bash
python -m pip install -e . -r requirements.txt     # on Kaggle, see docs/KAGGLE.md
cd contracts && npm install && npx hardhat compile && cd ..
```

The Llama models are gated on Hugging Face: accept the licence on the model page and log in with a read token
(`huggingface-cli login`, or a Kaggle secret). Never put the token in a file of this repository.

## Quick check (CPU, about five minutes)

```bash
python -m pytest -q                       # unit, end-to-end and parity tests
make smoke                                # all 7 systems x 6 attack settings x 3 seeds on synthetic toy data
cd contracts && npx hardhat test          # contract tests, including exact parity with the Python simulator
```

The toy dataset uses fictional entities, a TF-IDF retriever and a rule-based mock generator. It exercises every
code path but its numbers are **not** results and must not be reported.

## Reproducing the paper

| ID | Experiment | Command |
|---|---|---|
| E0 | dRAG reproduction | see `e0_drag_reproduction/README.md` |
| data | NQ, HotpotQA, MS MARCO sub-corpora | `python scripts/prepare_data.py --dataset all` |
| E1 | attacks against the targeted designs (H1) | `python scripts/run_experiment.py --config configs/experiments/e1_attacks.yaml` |
| E2, E3 | all systems x all attacks, 3 datasets (H2); farming dynamics | `... --config configs/experiments/e2_main.yaml` |
| E2 (8B) | same with Llama-3.1-8B | `... --config configs/experiments/e2_8b.yaml` |
| E4 | detection: feedback fraction and threshold | `... --config configs/experiments/e4_detection.yaml` |
| E5 | ablation of M1 to M5 | `... --config configs/experiments/e5_ablation.yaml` |
| E6 | sensitivity (six panels) | `... --config configs/experiments/e6_sensitivity.yaml` |
| E7 | adaptive adversary | `... --config configs/experiments/e7_adaptive.yaml` |
| E8 | on-chain versus centralized | `make node` in one terminal, then `... --config configs/experiments/e8_onchain.yaml` |
| E9 | gas per operation and batch size (H3) | `make gas` (writes `results/gas.json`) |
| E10 | CityKB case study (Glasgow, File S1 in `data/citykb/`) | `docs/CITYKB.md`, then `... --config configs/experiments/e10_citykb.yaml` |

Then:

```bash
python scripts/check_consistency.py       # internal checks of every run (must print "0 problems")
python scripts/make_tables.py             # paper_tables/*.tex  (+ bootstrap_e2.json)
python scripts/make_figures.py            # paper_figures/fig2_timeline.pdf, fig3_sensitivity.pdf
```

Useful options of `run_experiment.py`:

* `--dry-run` lists the runs; `--only dataset=nq system=credguard attack=A1 seed=42` runs a subset;
* `--set llm.max_tokens=16 stream.repeats=1` overrides any configuration key for every run;
* finished runs (with `metrics.json`) are skipped, so an interrupted session can be restarted with the same command.

**Compute.** One run is a stream of 1,500 queries processed in order (each answer changes the trust state used by
the next query), so runs cannot be batched across queries. Measure the time of one run first
(`--only dataset=nq system=credguard attack=A1 seed=42`) and multiply by the number of runs printed by `--dry-run`
(E2 alone has 378 runs).

## Outputs of one run

`results/<experiment>/<dataset>/<variant>/<system>/<attack>/seed<k>/`

| File | Content |
|---|---|
| `config.yaml` | the complete configuration of the run |
| `queries.jsonl` | one line per query: question, answer, correct, attack success, sampled sources, selected documents with relevance, gate and score, guard latency |
| `trust.csv` | trust of each attacking source and mean trust of the honest sources after every query |
| `events.json` | registrations, ingestions, substitutions, revocations |
| `metrics.json` | ASR, ACC, TTD, DW, FRR, stream description, latency, and (on chain) gas and the parity check |
| `chain.json` | on-chain mode only: every transaction with gas used |

Metric definitions are in `src/credrag/eval/metrics.py` and follow Section 3.5.4 of the paper.

## Main design decisions

`docs/DESIGN_NOTES.md` explains how each component maps to the paper's equations and algorithms, which parts are
re-implementations (and why), and every place where the code makes a choice that the paper text must state.

## Licence and citation

Code: MIT (see `LICENSE`). Datasets keep their own licences (BEIR subsets: CC BY-SA 4.0; PoisonedRAG texts: see
their repository). Please cite the paper (`CITATION.cff`) and the works whose data or code are used: BEIR, Natural
Questions, HotpotQA, MS MARCO, PoisonedRAG, dRAG, Contriever, bge-reranker, Llama 3.
