

const fs = require("fs");
const path = require("path");
const hre = require("hardhat");
const { defaultParams } = require("./params");

async function main() {
  const [operator, treasury] = await hre.ethers.getSigners();
  const over = process.env.CREDGUARD_PARAMS ? JSON.parse(process.env.CREDGUARD_PARAMS) : {};
  const params = defaultParams(over);
  const F = await hre.ethers.getContractFactory("CredGuardRegistry", operator);
  const c = await F.deploy(params, treasury.address);
  await c.waitForDeployment();
  const out = {
    network: hre.network.name, address: await c.getAddress(), operator: operator.address,
    treasury: treasury.address, params, deployedAt: new Date().toISOString(),
  };
  const dir = path.join(__dirname, "..", "deployments");
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, `${hre.network.name}.json`), JSON.stringify(out, null, 2));
  console.log(JSON.stringify(out, null, 2));
}

main().catch((e) => { console.error(e); process.exitCode = 1; });
