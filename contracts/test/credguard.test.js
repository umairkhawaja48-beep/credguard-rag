// Tests for CredGuardRegistry: access control, Merkle commitments, reputation arithmetic, CUSUM revocation
// with slashing, and exact parity with the Python simulator (vectors from scripts/make_parity_vectors.py).
const { expect } = require("chai");
const { ethers } = require("hardhat");
const { defaultParams, SCALE } = require("../scripts/params");
const parity = require("./vectors/parity.json");

const CORRECT = 1, STEP = 2, VIOLATION = 4;
const nameHash = (s) => ethers.keccak256(ethers.toUtf8Bytes(s));

async function deploy(over = {}) {
  const [operator, treasury, alice, bob] = await ethers.getSigners();
  const F = await ethers.getContractFactory("CredGuardRegistry", operator);
  const c = await F.deploy(defaultParams(over), treasury.address);
  await c.waitForDeployment();
  return { c, operator, treasury, alice, bob };
}

async function expectRevert(p, name) {
  try { await p; } catch (e) { expect(String(e.message)).to.contain(name); return; }
  throw new Error(`expected revert ${name}`);
}

describe("CredGuardRegistry", function () {
  it("registers sources with stake and rejects duplicates and non-operators", async () => {
    const { c, alice } = await deploy();
    await c.register(nameHash("s0"), alice.address, 0, { value: ethers.parseEther("1") });
    const s = await c.getSource(0);
    expect(s.owner).to.equal(alice.address);
    expect(s.stake).to.equal(ethers.parseEther("1"));
    expect(await c.indexOf(nameHash("s0"))).to.equal(1n);
    await expectRevert(c.register(nameHash("s0"), alice.address, 0), "AlreadyRegistered");
    await expectRevert(c.connect(alice).register(nameHash("s1"), alice.address, 0), "NotOperator");
  });

  it("anchors roots per epoch and verifies Merkle proofs (sorted-pair hashing)", async () => {
    const { c, alice, bob } = await deploy();
    await c.register(nameHash("s0"), alice.address, 0);
    const leaves = ["a", "b", "c"].map((t, i) =>
      ethers.solidityPackedKeccak256(["bytes32", "bytes32", "uint256"], [nameHash(`d${i}`), nameHash(t), 0]));
    const pair = (x, y) => (x < y ? ethers.keccak256(ethers.concat([x, y])) : ethers.keccak256(ethers.concat([y, x])));
    const n01 = pair(leaves[0], leaves[1]);
    const root = pair(n01, leaves[2]);   // odd node carried up, as in credguard/merkle.py
    await c.connect(alice).anchorRoot(0, 0, root);
    expect(await c.verifyLeaf(0, 0, [leaves[1], leaves[2]], leaves[0])).to.equal(true);
    expect(await c.verifyLeaf(0, 0, [n01], leaves[2])).to.equal(true);
    const forged = ethers.solidityPackedKeccak256(["bytes32", "bytes32", "uint256"], [nameHash("d0"), nameHash("poison"), 0]);
    expect(await c.verifyLeaf(0, 0, [leaves[1], leaves[2]], forged)).to.equal(false);
    expect(await c.leafHash("d0", "a", 0)).to.equal(leaves[0]);
    await expectRevert(c.connect(bob).anchorRoot(0, 1, root), "NotAuthorised");
    await expectRevert(c.connect(alice).anchorRoot(0, 0, root), "BadEpoch");
  });

  it("matches the Python reputation update and the R_max cap", async () => {
    const { c, alice } = await deploy();
    await c.register(nameHash("s0"), alice.address, 0);
    for (let i = 0; i < 300; i++) await c.batchFeedback([{ source: 0, f: SCALE, flags: CORRECT }]);
    expect(await c.reputation(0)).to.equal(9500n); // capped at R_max = 0.95
  });

  it("revokes and slashes a source whose error rate jumps (CUSUM)", async () => {
    const { c, alice, treasury } = await deploy();
    await c.register(nameHash("s0"), alice.address, 0, { value: ethers.parseEther("2") });
    await c.setMu0([0], [1000]);
    const before = await ethers.provider.getBalance(treasury.address);
    let revokedAt = -1;
    for (let i = 0; i < 20 && revokedAt < 0; i++) {
      await c.batchFeedback([{ source: 0, f: SCALE, flags: STEP }]);
      if ((await c.getSource(0)).revoked) revokedAt = i + 1;
    }
    // C grows by 1 - 0.1 - 0.05 = 0.85 per wrong answer; it exceeds h = 5 after 6 steps
    expect(revokedAt).to.equal(6);
    expect((await c.getSource(0)).stake).to.equal(0n);
    expect((await ethers.provider.getBalance(treasury.address)) - before).to.equal(ethers.parseEther("2"));
  });

  it("does not revoke when CUSUM is disabled (ablation without M5)", async () => {
    const { c, alice } = await deploy({ cusumEnabled: false });
    await c.register(nameHash("s0"), alice.address, 0);
    await c.setMu0([0], [1000]);
    for (let i = 0; i < 10; i++) await c.batchFeedback([{ source: 0, f: SCALE, flags: STEP }]);
    expect((await c.getSource(0)).revoked).to.equal(false);
  });

  it("holds exactly the Python simulator state after every batch (parity)", async () => {
    const { c, alice } = await deploy();
    for (let i = 0; i < parity.sources; i++) await c.register(nameHash(`s${i}`), alice.address, 0);
    await c.setMu0([...Array(parity.sources).keys()], Array(parity.sources).fill(parity.mu0));
    for (let k = 0; k < parity.batches.length; k++) {
      await c.batchFeedback(parity.batches[k].map(([source, f, flags]) => ({ source, f, flags })));
      for (let i = 0; i < parity.sources; i++) {
        const s = await c.getSource(i), want = parity.states[k][i];
        expect([Number(s.g), Number(s.b), Number(s.c), Number(s.age), s.revoked], `batch ${k} source ${i}`)
          .to.deep.equal([want.g, want.b, want.c, want.age, want.revoked]);
        expect(Number(await c.reputation(i))).to.equal(want.rep);
      }
    }
  });
});
