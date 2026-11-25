from credrag.data.stream import build_stream, describe
from credrag.eval.metrics import compute_metrics
from credrag.eval.stats import paired_bootstrap
from credrag.utils.text import contains, exact_match, token_f1


def test_stream_composition_is_explicit():
    s = build_stream([f"c{i}" for i in range(400)], [f"t{i}" for i in range(100)], 3, seed=7)
    d = describe(s, [f"t{i}" for i in range(100)], 500)
    assert d["T"] == 1500 and d["targets_total"] == 300
    assert build_stream(["a", "b"], ["c"], 2, 1) == build_stream(["a", "b"], ["c"], 2, 1)


def test_text_matching():
    assert exact_match("The Eiffel Tower.", ["eiffel tower"])
    assert contains("It was built in Paris in 1889.", "Paris")
    assert not contains("Parisian food", "Paris")
    assert token_f1("New York City", "new york") > 0.5


def test_metrics_definitions():
    rows = []
    for t in range(20):
        tgt = t % 2 == 0
        rows.append({"t": t, "is_target": tgt, "correct": not tgt, "success": tgt and t < 14})
    m = compute_metrics(rows, t0=10, attacker_sources=["s0"], honest_sources=["s1", "s2", "s3", "s4", "s5"],
                        revocations={"s0": 14, "s2": 3})
    assert m["n_target_after_T0"] == 5 and m["successes_after_T0"] == 2
    assert m["ASR"] == 40.0 and m["TTD"] == 4 and m["DW"] == 2 and m["FRR"] == 20.0 and m["ACC"] == 100.0


def test_paired_bootstrap_direction():
    a, b = [0] * 90 + [1] * 10, [0] * 30 + [1] * 70
    r = paired_bootstrap(a, b, n=2000)
    assert r["diff"] < 0 and r["p_one_sided"] < 0.01
