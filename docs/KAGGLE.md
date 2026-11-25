# Running on Kaggle (one or two T4 GPUs)

Settings that are known to work on Kaggle T4 notebooks (tested for E0 in November 2026: Python 3.13,
vLLM 0.18.1, torch 2.10.0+cu128, transformers 4.57.6).

1. Notebook settings: **GPU T4**, **Internet on**, Hugging Face token stored as a Kaggle secret (`HF_TOKEN`).
2. Every shell cell starts with `%%bash`.
3. `python -m venv` fails on Kaggle (no ensurepip); use uv:

```bash
%%bash
cd /kaggle/working
pip install -q uv
uv venv /kaggle/working/venv
git clone <your fork or upload of this repository> credguard-rag   # or unzip the uploaded archive
cd credguard-rag
uv pip install --python /kaggle/working/venv/bin/python -e . -r requirements.txt
```

4. Environment for every run (put it at the top of each cell):

```bash
export MPLBACKEND=Agg VLLM_USE_FLASHINFER_SAMPLER=0
export HF_TOKEN=...   # from the Kaggle secret, never written into a file
PY=/kaggle/working/venv/bin/python
```

5. vLLM on a T4 needs `dtype: half` (no bf16) and `attention_backend: TRITON_ATTN`; both are the defaults in
   `configs/default.yaml`. `gpu_memory_utilization: 0.70` leaves room for Contriever, the reranker and the span model.
6. Never load a model in a plain notebook cell before a run: the memory is held until the kernel restarts and vLLM
   then fails with "Free memory ... less than desired GPU memory utilization".
7. Long experiments: use **Save Version → Save & Run All** so they continue when the browser is closed. Runs are
   resumable: re-running the same command skips runs that have `metrics.json`. Copy `results/` to a Kaggle dataset
   or download it after each session.
8. Data preparation downloads BEIR (NQ about 0.5 GB) and Hugging Face datasets; run it once and save
   `data/processed/` as a Kaggle dataset to reuse it.
9. The contract (E8, E9) needs Node 22:

```bash
%%bash
curl -fsSL https://deb.nodesource.com/setup_22.x -o /tmp/ns.sh && bash /tmp/ns.sh && apt-get install -y nodejs
cd /kaggle/working/credguard-rag/contracts && npm ci && npx hardhat compile && npx hardhat test
nohup npx hardhat node > /kaggle/working/hardhat.log 2>&1 &
```
