# E0: reproduction of dRAG (Lu et al., arXiv:2511.07577)

Experiment E0 checks that the published dRAG system runs as reported **before** any attack is evaluated.
It uses the authors' own code, not the re-implementation in `src/credrag/systems/drag.py`.

* Code: <https://github.com/yining610/Reliable-dRAG>, pinned to commit `6890d07`.
* Setting: NQ with token-level pollution, Llama-3.2-3B-Instruct, six sources (pollution p = 0, 20, ..., 100 %),
  N = 5 sampled sources, M = 3 documents per source, top-K = 2, reliability weight 0.5, temperature 0,
  initial on-chain score 10 (stored as the integer 10000), MC-Shapley importance.
* Scored set: questions 501 to 1,334 of the authors' stream (`result/dRAG_polluted_token_llama32-3B.jsonl`).
* Pass rule: every reproduced accuracy within two standard errors (about 3.5 points for 834 questions) of
  dRAG Table 1: centralized (unreliable) 30.56, dRAG MC-Shapley 42.69, centralized (reliable) 44.24.
  RORA (49.90) is not reproduced, because its trained T5 evaluator is not released with the code.

## Files

| File | Purpose |
|---|---|
| `scripts/check_authors_log.py` | Recomputes 42.69 from the authors' log (no GPU). Fixes the metric before anything runs. |
| `scripts/make_source_configs.py` | Writes the six data-source configs for a run without Docker (Hardhat test accounts #1 to #6). |
| `scripts/register_sources.py` | Registers the six sources on the local chain with score 10000; `--restore` rebuilds a chain from saved scores. |
| `scripts/patch_batch_shap.py` | Sends all leave-one-out prompts of one question to vLLM in one batch (same prompts and decoding; only scheduling changes). |
| `scripts/restart_stack.sh` | Restarts chain, sources and LLM service so every run starts from scores of 10. |
| `scripts/run_e0.py` | Sends the authors' question stream to the service and logs every answer (`--mode drag` or `--mode central`, `--maxtry`). |
| `scripts/pilot_compare.py` | Compares a pilot with the authors' log (speed, answer agreement, score trajectory). |
| `scripts/replay_rerank.py` | Replays the reranker on the logged questions to compare source selection with the authors'. |
| `scripts/score_e0.py` | Accuracy on questions 501 to 1,334, mean and SD over runs. |
| `kaggle_cells/*.txt` | The exact Kaggle cells used (T4 GPU). |

## Steps

```bash
git clone https://github.com/yining610/Reliable-dRAG.git && cd Reliable-dRAG && git checkout 6890d07
python ../e0_drag_reproduction/scripts/check_authors_log.py result/dRAG_polluted_token_llama32-3B.jsonl
# expected: accuracy after 500 warmup: 42.69 (n = 834)
```

Then, on a GPU machine (Kaggle T4 works; see `docs/KAGGLE.md`):

1. Install the three services' requirements and Node 22; `cd drag_contract && npm ci`.
2. Start the Hardhat node and deploy (`npm run deploy:local`).
3. `python make_source_configs.py REPO` (paste the public test keys of Hardhat accounts #1 to #6), then
   `python register_sources.py REPO`, then start the six sources.
4. Edit `drag_llm_service/configs/config.yaml` to the paper setting above, add
   `random.seed(int(os.getenv("DRAG_SEED", "42")))` after `import random` in `drag_llm_service/app/server.py`
   (the repo does not seed source sampling), and start the service with `FLASK_DEBUG=false`.
5. Pilot of 40 to 50 questions, `pilot_compare.py`, then the full runs:
   `run_e0.py REPO out/drag_3b_seed42.jsonl --mode drag` (seeds 42, 43, 44) and the two centralized runs with
   `--mode central` (all six sources without reliability, and the clean source only).
6. `python score_e0.py out/drag_3b_seed4*.jsonl`, and the same for the centralized runs.

## Deviations that must be reported in the Methods section

1. **T4 settings** in `drag_llm_service/src/models/open_model.py`: `dtype="half"` (T4 has no bf16),
   `attention_backend="TRITON_ATTN"`, `max_model_len=32768`; `VLLM_USE_FLASHINFER_SAMPLER=0`.
2. **BM25 disabled in the hybrid reranker**: with BM25 the reranker selected documents of 60,000+ characters; without
   it, the replayed source selection matched the authors' log on 88 % of questions (`replay_rerank.py`).
3. **Failed questions**: the authors' log has 1,334 of 1,500 questions, because the service returns an error when a
   prompt has more than 900 pieces. `run_e0.py` logs every attempt; with `--maxtry 1` a failing question is skipped
   and written to `<out>.skipped`.
4. **MC-Shapley cost**: on one T4 the full MC-Shapley run takes days. If a cap on the number of analysed pieces
   is used (`kaggle_cells/02_pilot_capped_mcshapley.txt`, 200 pieces), report the cap and the number of questions kept,
   and compare with the authors' accuracy on the same subset.
5. The centralized baselines are not specified in detail by dRAG; the configuration above is our interpretation.

The recomputation of 42.69 from the authors' log runs on any machine; the GPU runs write `out/*.jsonl`, which `score_e0.py` turns into the rows of the paper's Table "e0".
