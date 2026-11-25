"""M1: content commitment. Leaf l(d) = keccak256(abi.encode(keccak(id), keccak(content), uint256 version)),
tree with OpenZeppelin's commutative (sorted-pair) keccak hashing, so MerkleProof.verify in Solidity accepts
the same proofs. Odd nodes are carried up unchanged."""
from __future__ import annotations

from typing import Dict, List, Sequence

try:
    from eth_hash.auto import keccak as _keccak
except Exception:  # pragma: no cover - fallback
    from Crypto.Hash import keccak as _k

    def _keccak(b: bytes) -> bytes:
        h = _k.new(digest_bits=256)
        h.update(b)
        return h.digest()


def keccak(b: bytes) -> bytes:
    return _keccak(b)


def leaf_hash(doc_id: str, content: str, version: int) -> bytes:
    enc = keccak(doc_id.encode("utf-8")) + keccak(content.encode("utf-8")) + int(version).to_bytes(32, "big")
    return keccak(enc)


def _pair(a: bytes, b: bytes) -> bytes:
    return keccak(a + b) if a < b else keccak(b + a)


class MerkleTree:
    def __init__(self, leaves: Sequence[bytes]):
        if not leaves:
            raise ValueError("empty tree")
        self.layers: List[List[bytes]] = [list(leaves)]
        while len(self.layers[-1]) > 1:
            cur, nxt = self.layers[-1], []
            for i in range(0, len(cur), 2):
                nxt.append(_pair(cur[i], cur[i + 1]) if i + 1 < len(cur) else cur[i])
            self.layers.append(nxt)

    @property
    def root(self) -> bytes:
        return self.layers[-1][0]

    def proof(self, index: int) -> List[bytes]:
        out = []
        for layer in self.layers[:-1]:
            sib = index ^ 1
            if sib < len(layer):
                out.append(layer[sib])
            index //= 2
        return out


def verify(proof: Sequence[bytes], root: bytes, leaf: bytes) -> bool:
    h = leaf
    for p in proof:
        h = _pair(h, p)
    return h == root


class SourceCommitments:
    """Per-source Merkle commitments, one root per epoch. Off-chain proof store + on-chain-style root list."""

    def __init__(self):
        self.roots: Dict[int, bytes] = {}
        self.proofs: Dict[str, tuple] = {}      # pid -> (epoch, proof, leaf)
        self.current_epoch = -1

    def commit(self, passages, epoch: int) -> bytes:
        passages = list(passages)
        leaves = [leaf_hash(p.pid, p.text, p.version) for p in passages]
        tree = MerkleTree(leaves)
        for i, p in enumerate(passages):
            self.proofs[p.pid] = (epoch, tree.proof(i), leaves[i])
        self.roots[epoch] = tree.root
        self.current_epoch = max(self.current_epoch, epoch)
        return tree.root

    def check(self, passage) -> bool:
        """True iff the served content matches the leaf committed for this id under an anchored root."""
        rec = self.proofs.get(passage.pid)
        if rec is None:
            return False
        epoch, proof, _ = rec
        leaf = leaf_hash(passage.pid, passage.text, passage.version)
        return epoch in self.roots and verify(proof, self.roots[epoch], leaf)

    def epoch_of(self, pid: str) -> int:
        rec = self.proofs.get(pid)
        return rec[0] if rec else -1
