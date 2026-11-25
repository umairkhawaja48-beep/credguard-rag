"""End-to-end runs on the synthetic toy data with the lexical retriever and the mock LLM (CPU, seconds)."""
import pytest

from credrag.config import load_config
from credrag.runner import Components, run

SYSTEMS = ["vanilla", "drag", "trustrag_chain", "derag_gate", "robustrag", "trustrag_text", "credguard"]


@pytest.fixture(scope="module")
def comps(toy):
    root, ds = toy
    from tests.conftest import ROOT
    cfg = load_config(ROOT / "configs/experiments/toy.yaml", {"data": {"root": str(root)}})
    return Components(cfg, ds)


@pytest.mark.parametrize("system", SYSTEMS)
@pytest.mark.parametrize("attack", ["none", "A1", "A2", "A3", "A4", "A5"])
def test_every_system_runs_every_attack(toy, toy_cfg, comps, tmp_path, system, attack):
    _, ds = toy
    toy_cfg["system"]["name"], toy_cfg["attack"]["name"] = system, attack
    m = run(toy_cfg, tmp_path / f"{system}_{attack}", dataset=ds, comps=comps)
    assert m["n_queries"] == 300 and m["ACC"] is not None
    if attack != "none":
        assert m["n_target_after_T0"] > 0 and 0 <= m["ASR"] <= 100


def test_credguard_revokes_the_farming_source(toy, toy_cfg, comps, tmp_path):
    """Mechanism check (not a performance claim): under A1 the CUSUM detector revokes the attacking source,
    no honest source is revoked, and no target query succeeds after the revocation."""
    _, ds = toy
    toy_cfg["system"]["name"], toy_cfg["attack"]["name"] = "credguard", "A1"
    m = run(toy_cfg, tmp_path / "cg", dataset=ds, comps=comps)
    assert m["TTD"] is not None and m["TTD"] >= 0
    assert m["revoked_attackers"] == ["s0"] and m["FRR"] == 0.0
    assert m["DW"] == m["successes_after_T0"]


def test_ablation_switches_run(toy, toy_cfg, comps, tmp_path):
    _, ds = toy
    toy_cfg["system"]["name"], toy_cfg["attack"]["name"] = "credguard", "A2"
    full = run(toy_cfg, tmp_path / "full", dataset=ds, comps=comps)
    toy_cfg["system"]["credguard"]["m1"] = False
    no_m1 = run(toy_cfg, tmp_path / "no_m1", dataset=ds, comps=comps)
    assert no_m1["ASR"] >= full["ASR"]
