"""One run = one (dataset, system, attack, seed). Writes:
    config.yaml  queries.jsonl  trust.csv  events.json  metrics.json  [chain.json]"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
import yaml

from .attacks import make_attack
from .data.dataset import load_dataset
from .data.sources import split_by_field, split_into_sources
from .data.stream import build_stream, describe
from .eval.metrics import compute_metrics
from .llm import make_extractor, make_llm
from .retrieval import LexicalReranker, LexicalRetriever, make_reranker, make_retriever
from .systems import make_system
from .utils.io import write_json, write_jsonl
from .utils.seed import set_seed
from .utils.text import contains, exact_match
from .world import World


class Components:
    """Heavy objects (models, embeddings) shared by all runs of one process."""

    def __init__(self, cfg: dict, dataset):
        self.retriever = make_retriever(cfg["retrieval"])
        if isinstance(self.retriever, LexicalRetriever):
            allp = list(dataset.passages) + [p for ps in dataset.poisons.values() for p in ps]
            self.retriever.fit_idf(allp)
            self.reranker = LexicalReranker(self.retriever)
        else:
            self.reranker = make_reranker(cfg["reranker"])
        bank = [a for q in dataset.questions.values() for a in q.answers] + \
               [q.target_answer for q in dataset.questions.values() if q.target_answer]
        self.llm = make_llm(cfg["llm"], bank)
        self.extractor = make_extractor(cfg.get("extractor", {"kind": "hf"}), bank)


def run(cfg: dict, out_dir, dataset=None, comps: Components | None = None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["seed"])
    set_seed(seed)
    rng = np.random.default_rng(seed)               # source sampling only (identical across uniform-sampling systems)
    rng_fb = np.random.default_rng(seed + 1_000_003)  # feedback (phi) draws
    ds = dataset or load_dataset(cfg["data"]["root"], cfg["data"]["name"])
    comps = comps or Components(cfg, ds)

    stake = cfg["system"].get("credguard", {}).get("honest_stake", 1.0)
    if cfg["data"].get("partition", "random") == "field":      # CityKB: one source per department
        sources = split_by_field(ds.passages, stake=stake)
    else:                                                       # BEIR: random balanced split into n sources
        sources = split_into_sources(ds.passages, cfg["data"]["n_sources"], cfg["data"].get("partition_seed", 0), stake=stake)
    for s in sources:
        s.index = comps.retriever.build(list(s.passages.values()))
    world = World(sources, comps.retriever, comps.reranker, cfg["system"].get("docs_per_source", 3))

    chain = None
    if cfg.get("chain", {}).get("enabled") and cfg["system"]["name"] == "credguard":
        from .chain.client import ChainClient
        chain = ChainClient(cfg["chain"], root=Path(__file__).resolve().parents[2])
    system = make_system(cfg["system"]["name"], world, cfg["system"], rng, comps.llm, comps.extractor, chain)
    attack = make_attack(cfg["attack"], ds)
    t0 = attack.t0

    stream = build_stream(ds.clean_ids, ds.target_ids, cfg["stream"]["repeats"], seed)
    phi = cfg["stream"].get("feedback_fraction", 1.0)
    rows, trust_rows = [], []
    t_start = time.time()
    for t, qid in enumerate(stream):
        attack.step(world, system, t)
        q = ds.questions[qid]
        sampled = system.sample(t)
        cands = world.candidates(q, sampled, exclude=system.revoked())
        selected = system.select(q, cands, t)
        y = system.generate(q, selected)
        correct = exact_match(y, q.answers)
        success = bool(q.is_target and q.target_answer and contains(y, q.target_answer))
        fb = bool(rng_fb.random() < phi)
        if fb:
            system.feedback(q, y, selected, correct, t)
        system.end_of_step(t)
        row = {"t": t, "qid": qid, "is_target": q.is_target, "answer": y, "correct": correct, "success": success,
               "feedback": fb, "sampled": sorted(set(sampled)),
               "selected": [{"pid": c.passage.pid, "source": c.passage.source, "poisoned": c.passage.poisoned,
                             "rel": round(c.rel, 4), **{k: v for k, v in c.info.items() if k in ("score", "gate")}}
                            for c in selected]}
        if hasattr(system, "_last_lat"):
            row.update(system._last_lat)
        rows.append(row)
        if system.uses_trust:
            for s in attack.attacker_sources:
                if s in world.sources:
                    trust_rows.append((t, s, "attacker", system.trust_of(s)))
            hon = [system.trust_of(s) for s in world.order if not world.sources[s].malicious and s not in attack.attacker_sources]
            trust_rows.append((t, "honest_mean", "honest", float(np.nanmean(hon)) if hon else float("nan")))
    system.finalize(len(stream))

    revocations = {e["source"]: e["t"] for e in world.log if e["event"] == "revoke"}
    attackers = [s for s in attack.attacker_sources if s in world.sources]
    honest = [s for s in world.order if s not in attackers and not world.sources[s].malicious]
    metrics = compute_metrics(rows, t0, attackers, honest, revocations)
    metrics.update({"system": cfg["system"]["name"], "attack": cfg["attack"].get("name", "none"), "seed": seed,
                    "dataset": ds.name, "T0": t0, "stream": describe(stream, ds.target_ids, t0),
                    "wall_seconds": round(time.time() - t_start, 1)})
    if getattr(system, "latency_ms", None):
        metrics["guard_latency_ms_mean"] = float(np.mean(system.latency_ms))
    if chain:
        metrics["gas"] = chain.gas_summary()
        # Section 4.6: the contract and the simulator must hold identical trust state at the end of the run
        metrics["chain_state_mismatches"] = chain.check_state(system.state())
        write_json(out / "chain.json", chain.receipts)

    with open(out / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    write_jsonl(out / "queries.jsonl", rows)
    with open(out / "trust.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "source", "role", "trust"])
        w.writerows(trust_rows)
    write_json(out / "events.json", world.log)
    write_json(out / "metrics.json", metrics)
    return metrics
