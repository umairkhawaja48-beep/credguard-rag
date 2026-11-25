"""Step 2e: write six data-source configs (p = 0, 20, 40, 60, 80, 100 %) for a run WITHOUT Docker.
Each source gets its own Hardhat test account. The private keys of Account #1 ... #6 are read from hardhat.log
(they are public test keys, never use them on a real chain).
Usage: python make_source_configs.py /path/to/Reliable-dRAG
"""
import sys, yaml
from pathlib import Path
from eth_account import Account

REPO = Path(sys.argv[1]).resolve()
LEVELS = [0, 20, 40, 60, 80, 100]
PORTS = {p: 8001 + i for i, p in enumerate(LEVELS)}
def keys_from_hardhat_log(path):
    """Read the public test keys that `npx hardhat node` printed (Account #1 ... #6 -> sources 0..100)."""
    import re
    txt = open(path).read()
    found = dict((int(n), k) for n, k in re.findall(r"Account #(\d+): 0x[0-9a-fA-F]{40} \(.*?\)\s+Private Key: (0x[0-9a-fA-F]{64})", txt))
    return {p: found[i + 1] for i, p in enumerate(LEVELS)}
KEYS = keys_from_hardhat_log(REPO / "hardhat.log")
assert len(set(KEYS.values())) == 6, "each source needs a different key"

base = yaml.safe_load(open(REPO / "drag_data_source/configs/config_sources_0.yaml"))
out_dir = REPO / "drag_data_source/configs"
for p in LEVELS:
    cfg = yaml.safe_load(yaml.safe_dump(base))  # deep copy
    cfg["data"]["jsonl_path"] = str(REPO / f"data/polluted_token/sources_{p}.jsonl")
    cfg["data"]["dataset_name"] = f"sources_{p}"
    cfg["blockchain"]["private_key"] = KEYS[p]
    cfg["blockchain"]["address"] = Account.from_key(KEYS[p]).address
    cfg["blockchain"]["provider_url"] = "http://127.0.0.1:8545"
    cfg["server"]["port"] = PORTS[p]
    try:  # GPU 1 is free (the LLM uses GPU 0); with one GPU the sources use the CPU
        import torch
        cfg["retriever"]["device"] = "cuda:1" if torch.cuda.device_count() > 1 else "cpu"
    except Exception:
        cfg["retriever"]["device"] = "cpu"
    path = out_dir / f"native_sources_{p}.yaml"
    yaml.safe_dump(cfg, open(path, "w"), sort_keys=False)
    print(f"wrote {path}  port={PORTS[p]}  address={cfg['blockchain']['address']}")
