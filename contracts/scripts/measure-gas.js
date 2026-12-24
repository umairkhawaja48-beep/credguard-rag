

const fs = require("fs");
const path = require("path");
const hre = require("hardhat");
const { defaultParams } = require("./params");

const GWEI = 0.09;
const ETH_USD = 4022.14;
const usd = (gas) => (gas * GWEI * 1e-9 * ETH_USD);
const PAPER = { gas_price_gwei: Number(process.env.GAS_GWEI || 0.5), eth_usd: Number(process.env.ETH_USD || 3000),
                date: process.env.PRICE_DATE || "SET PRICE_DATE (and GAS_GWEI, ETH_USD) TO REAL VALUES" };

async function gasOf(txPromise) {
  const tx = await txPromise;
  const r = await tx.wait();
  return Number(r.gasUsed);
}

async function main() {
  const { ethers } = hre;
  const [operator, treasury, ...owners] = await ethers.getSigners();
  const F = await ethers.getContractFactory("CredGuardRegistry", operator);
  const c = await F.deploy(defaultParams(), treasury.address);
  await c.waitForDeployment();
  const deployGas = Number((await c.deploymentTransaction().wait()).gasUsed);

  const N = 10;
  const reg = [];
  for (let i = 0; i < N; i++) {
    const name = ethers.keccak256(ethers.toUtf8Bytes(`s${i}`));
    reg.push(await gasOf(c.register(name, owners[i % owners.length].address, 50, { value: ethers.parseEther("1") })));
  }
  const anchor = [];
  for (let i = 0; i < N; i++) anchor.push(await gasOf(c.anchorRoot(i, 0, ethers.keccak256(ethers.toUtf8Bytes(`root${i}`)))));
  const mu0Gas = await gasOf(c.setMu0([...Array(N).keys()], Array(N).fill(1500)));

  const batches = {};
  for (const B of [1, 2, 5, 10, 20]) {
    const runs = [];
    for (let rep = 0; rep < 5; rep++) {
      const items = [];
      for (let j = 0; j < B; j++) {
        items.push({ source: (j + rep) % N, f: 10000, flags: (j % 2 === 0 ? 1 : 0) | 2 });
      }
      runs.push(await gasOf(c.batchFeedback(items)));
    }
    const mean = runs.reduce((a, b) => a + b, 0) / runs.length;
    batches[B] = { gas_per_batch: mean, gas_per_update: mean / B, usd_per_update: usd(mean / B) };
  }

  const NTOT = 20;
  const fresh = async () => {
    const cc = await F.deploy(defaultParams(), treasury.address);
    await cc.waitForDeployment();
    for (let i = 0; i < NTOT; i++) {
      const name = ethers.keccak256(ethers.toUtf8Bytes(`s${i}`));
      await (await cc.register(name, owners[i % owners.length].address, 50, { value: ethers.parseEther("1") })).wait();
      await (await cc.anchorRoot(i, 0, ethers.keccak256(ethers.toUtf8Bytes(`root${i}`)))).wait();
    }
    await (await cc.setMu0([...Array(NTOT).keys()], Array(NTOT).fill(1500))).wait();
    return cc;
  };
  const layout = async (pick) => {
    const runs = [];
    for (let rep = 0; rep < 3; rep++) {
      const cc = await fresh();
      const items = [];
      for (let j = 0; j < 20; j++) items.push({ source: pick(j, rep), f: 10000, flags: (j % 2 === 0 ? 1 : 0) | 2 });
      runs.push(await gasOf(cc.batchFeedback(items)));
    }
    const m = runs.reduce((x, y) => x + y, 0) / runs.length;
    return { gas_per_batch: m, gas_per_update: m / 20, usd_per_update: usd(m / 20) };
  };
  const batch20_20_sources = await layout((j) => j);
  const batch20_one_source = await layout((j, rep) => rep);

  const X = N, Y = N + 1;
  await (await c.register(ethers.keccak256(ethers.toUtf8Bytes("revX")), owners[0].address, 50, { value: ethers.parseEther("1") })).wait();
  await (await c.register(ethers.keccak256(ethers.toUtf8Bytes("revY")), owners[1].address, 50, { value: ethers.parseEther("1") })).wait();
  await (await c.setMu0([X, Y], [1000, 2000])).wait();
  for (let i = 0; i < 5; i++) await (await c.batchFeedback([{ source: X, f: 10000, flags: 2 }, { source: Y, f: 10000, flags: 2 }])).wait();
  const gX = await gasOf(c.batchFeedback([{ source: X, f: 10000, flags: 2 }]));
  const gY = await gasOf(c.batchFeedback([{ source: Y, f: 10000, flags: 2 }]));
  if (!(await c.getSource(X)).revoked || (await c.getSource(Y)).revoked) throw new Error("revocation setup failed");

  const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
  const out = {
    compiler: "solc 0.8.24, optimizer runs=200, evm cancun", gas_price_gwei: GWEI, eth_usd: ETH_USD,
    deploy: { gas: deployGas, usd: usd(deployGas) },
    register: { gas: mean(reg), usd: usd(mean(reg)) },
    anchorRoot: { gas: mean(anchor), usd: usd(mean(anchor)) },
    setMu0_10_sources: { gas: mu0Gas, usd: usd(mu0Gas) },
    batchFeedback: batches,
    batch20_20_different_sources: batch20_20_sources,
    batch20_one_source: batch20_one_source,
    revocation_extra: { gas: gX - gY, usd: usd(gX - gY), revoking_update_gas: gX, same_update_without_revocation: gY },
    pricing: { drag: { gas_price_gwei: GWEI, eth_usd: ETH_USD, source: "dRAG Table 3" }, paper: PAPER },
    drag_reference: { note: "dRAG paper Table 3", gas_n1: 71277, gas_per_update_n20: 31402 },
  };
  const dir = path.join(__dirname, "..", "..", "results");
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, "gas.json"), JSON.stringify(out, null, 2));
  console.log(JSON.stringify(out, null, 2));
}

main().catch((e) => { console.error(e); process.exitCode = 1; });
