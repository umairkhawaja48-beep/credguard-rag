// Hardhat configuration for the CredGuardRegistry contract.
// Compiler settings are pinned so gas numbers (paper Table 9, experiment E8) are reproducible.
//
// The compiler is the solc-js 0.8.24 build installed from npm (devDependency "solc"), so compiling does not
// need to download a native binary from binaries.soliditylang.org (often blocked on clusters and in Kaggle).
// solc-js and the native solc of the same version produce identical bytecode.
const path = require("path");
const { subtask } = require("hardhat/config");
const { TASK_COMPILE_SOLIDITY_GET_SOLC_BUILD } = require("hardhat/builtin-tasks/task-names");
require("@nomicfoundation/hardhat-ethers");

const SOLC_VERSION = "0.8.24";

subtask(TASK_COMPILE_SOLIDITY_GET_SOLC_BUILD, async (args, hre, runSuper) => {
  if (args.solcVersion === SOLC_VERSION) {
    const compilerPath = path.join(__dirname, "node_modules", "solc", "soljson.js");
    const solc = require("solc");
    return { compilerPath, isSolcJs: true, version: args.solcVersion, longVersion: solc.version() };
  }
  return runSuper();
});

module.exports = {
  solidity: {
    version: SOLC_VERSION,
    settings: { optimizer: { enabled: true, runs: 200 }, evmVersion: "cancun" },
  },
  networks: {
    hardhat: { chainId: 31337 },
    localhost: { url: "http://127.0.0.1:8545", chainId: 31337 },
  },
};
