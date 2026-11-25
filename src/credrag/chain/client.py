"""Web3 client for contracts/contracts/CredGuardRegistry.sol.

The client deploys a fresh registry per run with the run's own parameters (so ablations such as "without M2"
or "without M5" run on a contract with the same lambda, rho, R_max and CUSUM switch as the simulator), then
mirrors the CredGuard hooks:

    register(name, owner, stake, age)   -> register(keccak(name), owner address, age) with msg.value = stake ETH
    anchor(name, epoch, root)           -> anchorRoot(index, epoch, root)
    set_mu0({name: mu0_fp})             -> setMu0(indices, values)
    batch_feedback([(name, f_fp, flags)]) -> batchFeedback(items)

Every receipt is kept (gas, latency), and `check_state` compares the contract state with the simulator state.

Requirements: `pip install web3`, a running node (`cd contracts && npx hardhat node`) and the compiled
artifact (`npx hardhat compile`).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from ..credguard.fixedpoint import SCALE


def owner_address(owner: str) -> str:
    """Deterministic placeholder address for an owner label (owners do not sign in the simulation)."""
    from eth_utils import keccak, to_checksum_address
    return to_checksum_address(keccak(text=f"owner:{owner}")[-20:])


class ChainClient:
    def __init__(self, cfg: dict, root: str | Path = "."):
        from web3 import Web3
        self.Web3 = Web3
        self.w3 = Web3(Web3.HTTPProvider(cfg.get("rpc", "http://127.0.0.1:8545"), request_kwargs={"timeout": 120}))
        if not self.w3.is_connected():
            raise RuntimeError(f"no Ethereum node at {cfg.get('rpc')}; start one with `cd contracts && npx hardhat node`")
        art = Path(root) / cfg.get("artifact", "contracts/artifacts/contracts/CredGuardRegistry.sol/CredGuardRegistry.json")
        if not art.exists():
            raise FileNotFoundError(f"{art} not found; run `cd contracts && npm install && npx hardhat compile`")
        a = json.loads(art.read_text())
        self.abi, self.bytecode = a["abi"], a["bytecode"]
        accts = self.w3.eth.accounts
        self.operator, self.treasury = accts[0], accts[1]
        self.stake_unit_wei = int(cfg.get("stake_unit_eth", 1.0) * 10**18)
        self.contract = None
        self.index: Dict[str, int] = {}
        self.receipts: List[dict] = []

    # ------------------------------------------------------------------ deployment
    def deploy(self, lam_fp: int, rho_fp: int, rmax_fp: int, rhov_fp: int, h_fp: int, kappa_fp: int, cusum_enabled: bool):
        C = self.w3.eth.contract(abi=self.abi, bytecode=self.bytecode)
        params = (lam_fp, rho_fp, rmax_fp, rhov_fp, h_fp, kappa_fp, bool(cusum_enabled))
        tx = C.constructor(params, self.treasury).transact({"from": self.operator})
        r = self._wait("deploy", tx, 0)
        self.contract = self.w3.eth.contract(address=r.contractAddress, abi=self.abi)
        return r.contractAddress

    def _wait(self, kind: str, tx_hash, n_items: int):
        t0 = time.perf_counter()
        r = self.w3.eth.wait_for_transaction_receipt(tx_hash)
        if r.status != 1:
            raise RuntimeError(f"{kind} transaction reverted: {tx_hash.hex()}")
        self.receipts.append({"kind": kind, "tx": tx_hash.hex(), "gas": int(r.gasUsed), "items": n_items,
                              "block": int(r.blockNumber), "confirm_ms": (time.perf_counter() - t0) * 1000})
        return r

    def _send(self, kind: str, fn, n_items: int = 0, value: int = 0):
        return self._wait(kind, fn.transact({"from": self.operator, "value": value}), n_items)

    # ------------------------------------------------------------------ CredGuard hooks
    def register(self, name: str, owner: str, stake: float, age: int = 0):
        h = self.Web3.keccak(text=name)
        self._send("register", self.contract.functions.register(h, owner_address(owner), int(age)), 1,
                   value=int(round(stake * self.stake_unit_wei)))
        self.index[name] = len(self.index)

    def anchor(self, name: str, epoch: int, root: bytes):
        self._send("anchorRoot", self.contract.functions.anchorRoot(self.index[name], int(epoch), root), 1)

    def set_mu0(self, mu0: Dict[str, int]):
        names = [n for n, v in mu0.items() if v >= 0]
        if names:
            self._send("setMu0", self.contract.functions.setMu0([self.index[n] for n in names],
                                                                  [int(mu0[n]) for n in names]), len(names))

    def batch_feedback(self, items: Iterable[Tuple[str, int, int]]):
        items = [(self.index[s], int(f), int(fl)) for s, f, fl in items]
        if items:
            self._send("batchFeedback", self.contract.functions.batchFeedback(items), len(items))

    # ------------------------------------------------------------------ reporting
    def onchain_state(self) -> Dict[str, dict]:
        out = {}
        for name, i in self.index.items():
            s = self.contract.functions.getSource(i).call()
            # struct order: owner, stake, g, b, c, age, mu0, epoch, registered, revoked
            out[name] = {"g": s[2], "b": s[3], "c": s[4], "age": s[5], "revoked": s[9],
                         "rep": self.contract.functions.reputation(i).call() / SCALE}
        return out

    def check_state(self, sim_state: Dict[str, dict]) -> List[str]:
        """Names of sources whose (g, b, c, age, revoked) differ between contract and simulator."""
        on = self.onchain_state()
        keys = ("g", "b", "c", "age", "revoked")
        return [n for n, s in sim_state.items() if n in on and any(on[n][k] != s[k] for k in keys)]

    def gas_summary(self) -> dict:
        by: Dict[str, List[dict]] = {}
        for r in self.receipts:
            by.setdefault(r["kind"], []).append(r)
        out = {}
        for k, rs in by.items():
            gas = sum(r["gas"] for r in rs)
            items = sum(r["items"] for r in rs) or len(rs)
            out[k] = {"txs": len(rs), "gas_total": gas, "gas_per_tx": gas / len(rs), "gas_per_item": gas / items,
                      "confirm_ms_mean": sum(r["confirm_ms"] for r in rs) / len(rs)}
        return out
