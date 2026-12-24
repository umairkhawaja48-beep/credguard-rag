// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import {MerkleProof} from "@openzeppelin/contracts/utils/cryptography/MerkleProof.sol";

contract CredGuardRegistry {
    uint256 public constant SCALE = 10_000;
    uint32 public constant MU0_UNSET = type(uint32).max;

    uint8 internal constant CORRECT = 1;
    uint8 internal constant STEP = 2;
    uint8 internal constant VIOLATION = 4;

    struct Source {

        address owner;
        uint96 stake;

        uint64 g;
        uint64 b;
        uint64 c;
        uint32 age;
        uint32 mu0;

        uint32 epoch;
        bool registered;
        bool revoked;
    }

    struct Item {
        uint32 source;
        uint16 f;
        uint8 flags;
    }

    struct Params {
        uint32 lambda;
        uint32 rho;
        uint32 rMax;
        uint32 rhoV;
        uint32 h;
        uint32 kappa;
        bool cusumEnabled;
    }

    address public immutable operator;
    address public immutable treasury;
    Params public params;

    Source[] internal sources;
    mapping(bytes32 => uint32) public indexOf;
    mapping(uint32 => mapping(uint32 => bytes32)) public roots;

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

    function register(bytes32 nameHash, address owner, uint32 initialAge) external payable onlyOperator returns (uint32 idx) {
        if (indexOf[nameHash] != 0) revert AlreadyRegistered();
        idx = uint32(sources.length);
        sources.push(Source({owner: owner, stake: uint96(msg.value), g: 0, b: 0, c: 0, age: initialAge,
                             mu0: MU0_UNSET, epoch: 0, registered: true, revoked: false}));
        indexOf[nameHash] = idx + 1;
        emit Registered(idx, nameHash, owner, msg.value);
    }

    function anchorRoot(uint32 idx, uint32 epoch, bytes32 root) external {
        Source storage s = _get(idx);
        if (msg.sender != s.owner && msg.sender != operator) revert NotAuthorised();
        if (epoch < s.epoch || (epoch == s.epoch && roots[idx][epoch] != bytes32(0))) revert BadEpoch();
        s.epoch = epoch;
        roots[idx][epoch] = root;
        emit Anchored(idx, epoch, root);
    }

    function verifyLeaf(uint32 idx, uint32 epoch, bytes32[] calldata proof, bytes32 leaf) external view returns (bool) {
        bytes32 r = roots[idx][epoch];
        return r != bytes32(0) && MerkleProof.verifyCalldata(proof, r, leaf);
    }

    function leafHash(string calldata docId, string calldata content, uint256 version) external pure returns (bytes32) {
        return keccak256(abi.encodePacked(keccak256(bytes(docId)), keccak256(bytes(content)), version));
    }

    function setMu0(uint32[] calldata idx, uint32[] calldata mu0) external onlyOperator {
        for (uint256 i = 0; i < idx.length; ++i) {
            _get(idx[i]).mu0 = mu0[i];
            emit Mu0Set(idx[i], mu0[i]);
        }
    }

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
