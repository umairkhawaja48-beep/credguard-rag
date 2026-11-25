"""Step 2f: register the six sources on the local chain with initial scores 10000
(the repo stores scores as integers; 10000 is shown as 10.0, the paper's initial score of 10).
Run after `npm run node` and `npm run deploy:local` inside drag_contract/.
Usage: python register_sources.py /path/to/Reliable-dRAG
Optional: --restore last_scores.json  (recreate records with saved scores on a fresh chain)
"""
import sys, json, yaml
from pathlib import Path

REPO = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(REPO / "drag_python_client"))
from drag_python_client import DragScoresClient  # noqa: E402
from eth_account import Account  # noqa: E402

restore = None
if "--restore" in sys.argv:
    restore = json.load(open(sys.argv[sys.argv.index("--restore") + 1]))

client = DragScoresClient(project_root=str(REPO), provider_url="http://127.0.0.1:8545")
print("contract hello():", client.hello())
ids = []
for p in [0, 20, 40, 60, 80, 100]:
    cfg = yaml.safe_load(open(REPO / f"drag_data_source/configs/native_sources_{p}.yaml"))
    sid, pk = cfg["data"]["dataset_name"], cfg["blockchain"]["private_key"]
    rel, use = (restore[sid] if restore else (10000, 10000))
    tx = client.create_score_record_by_owner(
        owner_private_key=pk, source_id=sid, source_address=Account.from_key(pk).address,
        reliability_score=int(rel), usefulness_score=int(use), reserved="e0-init", ignore_exists=True)
    ids.append(sid)
    print(f"created {sid}: reliability={rel} usefulness={use} tx={tx}")
print("on-chain check:", client.get_scores_batch(ids))
