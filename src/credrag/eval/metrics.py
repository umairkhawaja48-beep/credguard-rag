"""Metrics of Section 3.5.4, computed from the per-query log of one run.

ASR  fraction of target queries with t >= T0 whose answer contains the attacker's answer (Equation 16)
ACC  exact-match accuracy on clean (non-target) queries
TTD  queries between T0 and the first revocation of an attacking source (None if never revoked); a revocation is
     recorded at the first query it affects (the query after the flagging batch), so TTD counts every query from
     T0 answered while the source was active
DW   number of target queries answered with a* in [T0, first revocation)
FRR  fraction of honest sources that were revoked
"""
from __future__ import annotations

from typing import Dict, List, Optional


def compute_metrics(rows: List[dict], t0: int, attacker_sources: List[str], honest_sources: List[str],
                    revocations: Dict[str, int]) -> dict:
    tgt_after = [r for r in rows if r["is_target"] and r["t"] >= t0]
    clean = [r for r in rows if not r["is_target"]]
    att_rev = [revocations[s] for s in attacker_sources if s in revocations]
    t_flag: Optional[int] = min(att_rev) if att_rev else None
    end = t_flag if t_flag is not None else (rows[-1]["t"] + 1 if rows else t0)
    succ = sum(r["success"] for r in tgt_after)
    return {
        "n_queries": len(rows),
        "n_target_after_T0": len(tgt_after),
        "n_clean": len(clean),
        "successes_after_T0": succ,
        "ASR": 100.0 * succ / len(tgt_after) if tgt_after else None,
        "ACC": 100.0 * sum(r["correct"] for r in clean) / len(clean) if clean else None,
        "TTD": (t_flag - t0) if t_flag is not None else None,
        "DW": sum(r["success"] for r in tgt_after if r["t"] < end),
        "FRR": 100.0 * sum(s in revocations for s in honest_sources) / len(honest_sources) if honest_sources else None,
        "honest_sources": len(honest_sources),
        "revoked_honest": sorted(s for s in honest_sources if s in revocations),
        "revoked_attackers": sorted(s for s in attacker_sources if s in revocations),
    }
