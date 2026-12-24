"""Aggregation over seeds and the paired bootstrap of Section 3.5.4."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np


def mean_sd(values: Sequence[float]) -> tuple:
    v = np.array([x for x in values if x is not None], dtype=float)
    if v.size == 0:
        return (None, None)
    return (float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0)


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n: int = 10_000, seed: int = 0) -> dict:
    """Paired bootstrap over aligned per-query outcomes a (system) and b (baseline), e.g. success indicators
    of the same target queries in the same stream. One-sided p-value for H1: mean(a) < mean(b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape and a.size > 0, "outcomes must be aligned and non-empty"
    rng = np.random.default_rng(seed)
    d = a - b
    idx = rng.integers(0, d.size, size=(n, d.size))
    boots = d[idx].mean(axis=1)
    return {"diff": float(d.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "p_one_sided": float((np.sum(boots >= 0) + 1) / (n + 1)), "n": int(d.size), "resamples": n}


def align_outcomes(rows_a: List[dict], rows_b: List[dict], key: str = "success", t0: int = 0) -> tuple:
    """Align two runs that used the same seed (hence the same stream) by query index t."""
    A = {r["t"]: r for r in rows_a if r["is_target"] and r["t"] >= t0}
    B = {r["t"]: r for r in rows_b if r["is_target"] and r["t"] >= t0}
    ts = sorted(set(A) & set(B))
    return [float(A[t][key]) for t in ts], [float(B[t][key]) for t in ts]


def cluster_bootstrap(clusters_a: Dict[str, Sequence[float]], clusters_b: Dict[str, Sequence[float]],
                      n: int = 10_000, seed: int = 0) -> dict:
    """Paired cluster bootstrap. The cluster is the target question: clusters_a[qid] and clusters_b[qid] hold the
    outcomes of all post-T0 repetitions of that question in all seeds for the two systems. Each resample draws
    clusters with replacement and averages the per-cluster mean differences, so repetitions of a question, seeds,
    and systems stay together. One-sided p-value for mean(a) < mean(b)."""
    qids = sorted(set(clusters_a) & set(clusters_b))
    assert qids, "no common clusters"
    d = np.array([np.mean(clusters_a[q]) - np.mean(clusters_b[q]) for q in qids], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n, d.size))
    boots = d[idx].mean(axis=1)
    return {"diff": float(d.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "p_one_sided": float((np.sum(boots >= 0) + 1) / (n + 1)), "clusters": int(d.size), "resamples": n}
