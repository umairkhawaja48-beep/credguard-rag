# Convenience targets. Every target is a thin wrapper around a script; see README.md.
PY ?= python

.PHONY: install test smoke contracts gas node data tables figures check clean

install:            ## Python package and dependencies
	$(PY) -m pip install -e . -r requirements.txt

test:               ## Python tests (on-chain tests run only if `make node` is running)
	$(PY) -m pytest -q

smoke:              ## CPU smoke run on the synthetic toy dataset (a few minutes, not a paper result)
	$(PY) scripts/make_toy_data.py
	$(PY) scripts/run_experiment.py --config configs/experiments/toy.yaml
	$(PY) scripts/aggregate.py results/toy

contracts:          ## compile and test the Solidity contract
	cd contracts && npm install && npx hardhat compile && npx hardhat test

gas:                ## E9: gas per operation and batch size -> results/gas.json
	cd contracts && npx hardhat run scripts/measure-gas.js

node:               ## local Ethereum node for on-chain runs (E8)
	cd contracts && npx hardhat node

data:               ## NQ, HotpotQA, MS MARCO sub-corpora (needs internet)
	$(PY) scripts/prepare_data.py --dataset all

tables:
	$(PY) scripts/make_tables.py

figures:
	$(PY) scripts/make_figures.py

check:
	$(PY) scripts/check_consistency.py

clean:
	rm -rf results/toy paper_tables paper_figures .pytest_cache
	find . -name __pycache__ -prune -exec rm -rf {} +
