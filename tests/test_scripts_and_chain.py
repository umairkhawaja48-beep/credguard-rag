"""Experiment grid expansion, table generation, the adaptive attack, and (when a node is running) on-chain parity."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from credrag.config import load_config
from credrag.runner import run

from .conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))


def _count(cfg_name):
    from run_experiment import expand
    return len(list(expand(load_config(ROOT / "configs" / "experiments" / cfg_name))))


def test_grid_sizes_match_the_experiment_plan():
    assert _count("e2_main.yaml") == 3 * 7 * 6 * 3
    assert _count("e1_attacks.yaml") == 1 * 4 * 6 * 3
    assert _count("e4_detection.yaml") == 5 * 3
    assert _count("e5_ablation.yaml") == 5 * 6 * 3
    assert _count("e6_sensitivity.yaml") == (5 * 2 + 4 + 3 * 2 + 4 * 2 + 3 * 2 + 3 * 2) * 3
    assert _count("e8_onchain.yaml") == 2 * 6 * 3
    assert _count("e10_citykb.yaml") == 3 * 2 * 3


def test_grid_overrides_are_applied():
    from run_experiment import expand
    runs = list(expand(load_config(ROOT / "configs" / "experiments" / "e5_ablation.yaml")))
    no_m3 = [c for c in runs if c["variant"] == "no_m3"]
    assert no_m3 and all(c["system"]["credguard"]["m3"] is False for c in no_m3)
    assert all(c["system"]["credguard"]["m1"] is True for c in no_m3)
    e6 = list(expand(load_config(ROOT / "configs" / "experiments" / "e6_sensitivity.yaml")))
    sybil = [c for c in e6 if c["variant"].startswith("m=")]
    assert {c["attack"]["name"] for c in sybil} == {"A3"} and {c["attack"]["m"] for c in sybil} == {1, 3, 6, 12}


def test_adaptive_attack_registers_late_sources_in_probation(toy, toy_cfg):
    _, ds = toy
    cfg = json.loads(json.dumps(toy_cfg))
    cfg["system"]["name"] = "credguard"
    cfg["attack"].update(name="adaptive", owners=2, sources_per_owner=1, stake=1.0, t_register=0, mirror_passages=50)
    with tempfile.TemporaryDirectory() as d:
        m = run(cfg, d, dataset=ds)
        events = json.loads((Path(d) / "events.json").read_text())
    regs = [e for e in events if e["event"] == "register"]
    assert {e["source"] for e in regs} == {"col0_0", "col1_0"}
    assert m["ASR"] is not None


def test_tables_and_consistency_on_toy_results(toy, toy_cfg, tmp_path):
    _, ds = toy
    cfg = toy_cfg
    exp = tmp_path / "e2_main" / "nq" / "default"
    for s in ("vanilla", "drag", "credguard"):
        for att in ("none", "A1"):
            c = json.loads(json.dumps(cfg))
            c["system"]["name"], c["attack"]["name"] = s, att
            run(c, exp / s / att / "seed42", dataset=ds)
    out = tmp_path / "tables"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_tables.py"), "--results", str(tmp_path),
                        "--out", str(out), "--resamples", "200"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "CredGuard" in (out / "e2.tex").read_text()
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_consistency.py"), "--results", str(tmp_path)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout


def _node_up():
    try:
        from web3 import Web3
        return Web3(Web3.HTTPProvider("http://127.0.0.1:8545")).is_connected() and \
            (ROOT / "contracts/artifacts/contracts/CredGuardRegistry.sol/CredGuardRegistry.json").exists()
    except Exception:
        return False


@pytest.mark.skipif(not _node_up(), reason="needs web3, a compiled contract and `npx hardhat node`")
def test_onchain_state_equals_simulator(toy, toy_cfg):
    _, ds = toy
    cfg = json.loads(json.dumps(toy_cfg))
    cfg["system"]["name"], cfg["attack"]["name"], cfg["chain"]["enabled"] = "credguard", "A1", True
    with tempfile.TemporaryDirectory() as d:
        m = run(cfg, d, dataset=ds)
    assert m["chain_state_mismatches"] == []
    assert m["gas"]["batchFeedback"]["txs"] > 0


@pytest.mark.skipif(not _node_up(), reason="needs web3, a compiled contract and `npx hardhat node`")
def test_python_leaf_hash_equals_solidity():
    from web3 import Web3
    from credrag.chain.client import ChainClient
    from credrag.credguard.merkle import leaf_hash
    c = ChainClient({"rpc": "http://127.0.0.1:8545"}, root=ROOT)
    c.deploy(9800, 20000, 9500, 10000, 50000, 500, True)
    for pid, text, v in [("d0", "a", 0), ("nq:123", "Some passage text with ünïcode.", 3)]:
        assert c.contract.functions.leafHash(pid, text, v).call() == leaf_hash(pid, text, v)
