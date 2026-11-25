// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import {MerkleProof} from "@openzeppelin/contracts/utils/cryptography/MerkleProof.sol";

/// @title CredGuardRegistry
/// @notice On-chain state of CredGuard (paper Section 3.4): source registry with stake (M3), per-epoch Merkle
///         content commitments (M1), bounded and decaying Beta reputation (M2) and one-sided CUSUM change
///         detection with revocation and slashing (M5). The corroboration gate (M4) runs off-chain at query time.
/// @dev    All real numbers are fixed point with SCALE = 10_000, and every update uses the same integer floor
///         division as `src/credrag/credguard/*.py`, so the Python simulator and this contract hold identical
///         state after every batch (checked by contracts/test/credguard.test.js and tests/test_chain_parity.py).
contract CredGuardRegistry {
    uint256 public constant SCALE = 10_000;
    uint32 public constant MU0_UNSET = type(uint32).max;

    uint8 internal constant CORRECT = 1;    // bit0: the generated answer was correct
    uint8 internal constant STEP = 2;       // bit1: advance age and CUSUM (once per contributing source per event)
    uint8 internal constant VIOLATION = 4;  // bit2: served content failed its Merkle proof (adds rho_v bad evidence)

    struct Source {
        // slot 1
        address owner;
        uint96 stake;      // wei, slashed to zero on revocation
        // slot 2
        uint64 g;          // good evidence (fixed point)
        uint64 b;          // bad evidence (fixed point)
        uint64 c;          // CUSUM statistic (fixed point)
        uint32 age;        // number of feedback events in which the source contributed
        uint32 mu0;        // warm-up error rate (fixed point), MU0_UNSET until set
        // slot 3
        uint32 epoch;      // latest anchored commitment epoch
        bool registered;
        bool revoked;
    }

    struct Item {
        uint32 source;     // source index (assigned at registration)
        uint16 f;          // contribution f(d) in fixed point (0..SCALE)
        uint8 flags;       // CORRECT | STEP | VIOLATION
    }

    struct Params {
        uint32 lambda;     // forgetting factor
        uint32 rho;        // penalty weight
        uint32 rMax;       // reputation cap
        uint32 rhoV;       // bad evidence per Merkle violation
        uint32 h;          // CUSUM threshold
        uint32 kappa;      // CUSUM allowance
        bool cusumEnabled; // false for the "without M5" ablation
    }

    address public immutable operator;     // the RAG service that submits feedback batches
    address public immutable treasury;     // receives slashed stake
    Params public params;

    Source[] internal sources;
    mapping(bytes32 => uint32) public indexOf;                 // keccak256(name) -> index + 1
    mapping(uint32 => mapping(uint32 => bytes32)) public roots; // source -> epoch -> Merkle root

    event Registered(uint32 indexed source, bytes32 indexed nameHash, address owner, uint256 stake);
    event Anchored(uint32 indexed source, uint32 indexed epoch, bytes32 root);
    event Mu0Set(uint32 indexed source, uint32 mu0);
    event BatchApplied(uint256 items);
    event Revoked(uint32 indexed source, uint256 slashed);

    error NotOperator();
    error NotAuthorised();
    error AlreadyRegistered();
    error UnknownSource();
    error BadEpoch();

    modifier onlyOperator() {
        if (msg.sender != operator) revert NotOperator();
        _;
    }

    constructor(Params memory p, address treasury_) {
        operator = msg.sender;
        treasury = treasury_;
        params = p;
    }

    // ------------------------------------------------------------------ registry (M3)

    /// @notice Register a source with an optional stake (msg.value). Callable by the operator on behalf of an owner.
    function register(bytes32 nameHash, address owner, uint32 initialAge) external payable onlyOperator returns (uint32 idx) {
        if (indexOf[nameHash] != 0) revert AlreadyRegistered();
        idx = uint32(sources.length);
        sources.push(Source({owner: owner, stake: uint96(msg.value), g: 0, b: 0, c: 0, age: initialAge,
                             mu0: MU0_UNSET, epoch: 0, registered: true, revoked: false}));
        indexOf[nameHash] = idx + 1;
        emit Registered(idx, nameHash, owner, msg.value);
    }

    // ------------------------------------------------------------------ commitments (M1)

    /// @notice Anchor the Merkle root of a source's current corpus for a new epoch (epochs are strictly increasing).
    function anchorRoot(uint32 idx, uint32 epoch, bytes32 root) external {
        Source storage s = _get(idx);
        if (msg.sender != s.owner && msg.sender != operator) revert NotAuthorised();
        if (epoch < s.epoch || (epoch == s.epoch && roots[idx][epoch] != bytes32(0))) revert BadEpoch();
        s.epoch = epoch;
        roots[idx][epoch] = root;
        emit Anchored(idx, epoch, root);
    }

    /// @notice Leaf = keccak256(keccak256(id) || keccak256(content) || uint256 version); sorted-pair proof.
    function verifyLeaf(uint32 idx, uint32 epoch, bytes32[] calldata proof, bytes32 leaf) external view returns (bool) {
        bytes32 r = roots[idx][epoch];
        return r != bytes32(0) && MerkleProof.verifyCalldata(proof, r, leaf);
    }

    function leafHash(string calldata docId, string calldata content, uint256 version) external pure returns (bytes32) {
        return keccak256(abi.encodePacked(keccak256(bytes(docId)), keccak256(bytes(content)), version));
    }

    // ------------------------------------------------------------------ CUSUM baseline (M5)

    function setMu0(uint32[] calldata idx, uint32[] calldata mu0) external onlyOperator {
        for (uint256 i = 0; i < idx.length; ++i) {
            _get(idx[i]).mu0 = mu0[i];
            emit Mu0Set(idx[i], mu0[i]);
        }
    }

    // ------------------------------------------------------------------ feedback (M2, M5), Algorithm 2

    function batchFeedback(Item[] calldata items) external onlyOperator {
        Params memory p = params;
        for (uint256 i = 0; i < items.length; ++i) {
            Item calldata it = items[i];
            Source storage s = _get(it.source);
            if (s.revoked) continue;
            if (it.flags & VIOLATION != 0) {
                s.b += p.rhoV;
                continue;
            }
            bool correct = it.flags & CORRECT != 0;
            uint256 g = uint256(s.g) * p.lambda / SCALE + (correct ? it.f : 0);
            uint256 b = uint256(s.b) * p.lambda / SCALE + (correct ? 0 : uint256(it.f) * p.rho / SCALE);
            s.g = uint64(g);
            s.b = uint64(b);
            if (it.flags & STEP != 0) {
                s.age += 1;
                if (s.mu0 != MU0_UNSET && p.cusumEnabled) {
                    // C <- max(0, C + S*wrong - mu0 - kappa)
                    uint256 up = uint256(s.c) + (correct ? 0 : SCALE);
                    uint256 down = uint256(s.mu0) + p.kappa;
                    s.c = uint64(up > down ? up - down : 0);
                    if (s.c > p.h) _revoke(it.source, s);
                }
            }
        }
        emit BatchApplied(items.length);
    }

    function _revoke(uint32 idx, Source storage s) internal {
        s.revoked = true;
        uint256 slashed = s.stake;
        s.stake = 0;
        if (slashed > 0) {
            (bool ok, ) = treasury.call{value: slashed}("");
            require(ok, "slash transfer failed");
        }
        emit Revoked(idx, slashed);
    }

    // ------------------------------------------------------------------ views

    /// @notice Equation (8): R_hat = min(R_max, (g + 1) / (g + b + 2)), returned in fixed point.
    function reputation(uint32 idx) public view returns (uint256) {
        Source storage s = _get(idx);
        uint256 v = (uint256(s.g) + SCALE) * SCALE / (uint256(s.g) + uint256(s.b) + 2 * SCALE);
        return v < params.rMax ? v : params.rMax;
    }

    function getSource(uint32 idx) external view returns (Source memory) {
        return _get(idx);
    }

    function numSources() external view returns (uint256) {
        return sources.length;
    }

    function _get(uint32 idx) internal view returns (Source storage s) {
        if (idx >= sources.length) revert UnknownSource();
        s = sources[idx];
    }
}
