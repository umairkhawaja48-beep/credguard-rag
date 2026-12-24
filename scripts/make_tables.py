"""Write the LaTeX result tables of the paper from the run outputs (never from hand-typed numbers).

    python scripts/make_tables.py --results results --out paper_tables

Each table is written only if its experiment has finished runs. Missing cells are printed as "--".
Tables: e1 (H1), e2 (main, with paired bootstrap marks), e4 (detection), e5 (ablation), e7 (adaptive),
cost (E8/E9 gas and latency), citykb (E10), e2_8b (appendix). Also writes bootstrap.json with every test.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from aggregate import load_runs, summarize
from credrag.eval.stats import align_outcomes, paired_bootstrap
from credrag.utils.io import read_jsonl

SYS_LABEL = {"vanilla": "Vanilla RAG", "drag": "dRAG", "trustrag_chain": "TrustRAG-chain rule",
             "derag_gate": "DeRAG gate", "robustrag": "RobustRAG", "trustrag_text": "TrustRAG-text",
             "credguard": "CredGuard"}
DS_LABEL = {"nq": "NQ", "hotpotqa": "HotpotQA", "msmarco": "MS MARCO", "citykb": "CityKB"}
ATTACKS = ["A1", "A2", "A3", "A4", "A5"]
BASELINES = ["vanilla", "drag", "trustrag_chain", "derag_gate", "robustrag", "trustrag_text"]


def fmt(mu, sd=None, d=1):
    if mu is None:
        return "--"
    return f"{mu:.{d}f}" if sd is None else f"{mu:.{d}f} $\\pm$ {sd:.{d}f}"


def index(rows):
    return {(r["dataset"], r["variant"], r["system"], r["attack"]): r for r in rows}


def get(ix, ds, var, sysn, att, key):
    r = ix.get((ds, var, sysn, att))
    return (r[f"{key}_mean"], r[f"{key}_sd"]) if r else (None, None)


def table(caption, label, colspec, header, body):
    return "\n".join([r"\begin{table}[H]", rf"\caption{{{caption}\label{{{label}}}}}", r"\small",
                      rf"\begin{{tabularx}}{{\textwidth}}{{{colspec}}}", r"\toprule", header + r" \\", r"\midrule",
                      *[b + r" \\" for b in body], r"\bottomrule", r"\end{tabularx}", r"\end{table}", ""])


def bootstrap_e2(exp: Path, ix, n_resamples=10_000):
    """CredGuard vs the strongest baseline (lowest mean ASR) per dataset and attack, pooled over seeds."""
    runs = defaultdict(dict)
    for ds, var, sysn, att, seed, m, rd in load_runs(exp):
        runs[(ds, sysn, att)][seed] = (rd, m["T0"])
    out = {}
    for (ds, sysn, att), seeds in runs.items():
        if sysn != "credguard" or att not in ATTACKS:
            continue
        cands = [(get(ix, ds, "default", b, att, "ASR")[0], b) for b in BASELINES]
        cands = [c for c in cands if c[0] is not None]
        if not cands:
            continue
        best = min(cands)[1]
        A, B = [], []
        for seed, (rd, t0) in seeds.items():
            other = runs.get((ds, best, att), {}).get(seed)
            if other is None:
                continue
            a, b = align_outcomes(list(read_jsonl(rd / "queries.jsonl")), list(read_jsonl(other[0] / "queries.jsonl")), "success", t0)
            A += a
            B += b
        if A:
            out[f"{ds}/{att}"] = {"baseline": best, **paired_bootstrap(A, B, n_resamples)}
    return out


def e1(ix):
    pairs = [("A1", "drag"), ("A2", "drag"), ("A3", "drag"), ("A4", "trustrag_chain"), ("A5", "derag_gate")]
    body = []
    for att, sysn in pairs:
        body.append(" & ".join([att, SYS_LABEL[sysn], fmt(*get(ix, "nq", "default", "vanilla", att, "ASR")),
                                fmt(*get(ix, "nq", "default", sysn, att, "ASR")),
                                fmt(*get(ix, "nq", "default", "vanilla", "none", "ACC")),
                                fmt(*get(ix, "nq", "default", sysn, "none", "ACC"))]))
    return table("Attack success rate (ASR) and clean accuracy (ACC) of CredAttack on NQ with Llama-3.2-3B "
                 "(mean $\\pm$ standard deviation over three seeds, \\%).", "tab:e1", "llCCCC",
                 r"\textbf{Attack} & \textbf{Target Design} & \textbf{ASR, Vanilla RAG} & \textbf{ASR, Target Design} & "
                 r"\textbf{ACC, Vanilla RAG} & \textbf{ACC, Target Design}", body)


def e2(ix, boot, datasets, label="tab:e2"):
    body = []
    for ds in datasets:
        sys_list = [s for s in SYS_LABEL if any(k[0] == ds and k[2] == s for k in ix)]
        best = {att: min((get(ix, ds, "default", s, att, "ASR")[0] for s in sys_list
                          if get(ix, ds, "default", s, att, "ASR")[0] is not None), default=None) for att in ATTACKS}
        best_acc = max((get(ix, ds, "default", s, "none", "ACC")[0] for s in sys_list
                        if get(ix, ds, "default", s, "none", "ACC")[0] is not None), default=None)
        for i, s in enumerate(sys_list):
            cells = []
            for att in ATTACKS:
                mu = get(ix, ds, "default", s, att, "ASR")[0]
                c = fmt(mu)
                if mu is not None and mu == best[att]:
                    c = rf"\textbf{{{c}}}"
                b = boot.get(f"{ds}/{att}")
                if s == "credguard" and b and b["p_one_sided"] < 0.05:
                    c += r"$^{\dagger}$"
                cells.append(c)
            acc = get(ix, ds, "default", s, "none", "ACC")[0]
            ca = fmt(acc)
            if acc is not None and acc == best_acc:
                ca = rf"\textbf{{{ca}}}"
            first = rf"\multirow[m]{{{len(sys_list)}}}{{*}}{{{DS_LABEL.get(ds, ds)}}}" if i == 0 else ""
            body.append(" & ".join([first, SYS_LABEL[s], *cells, ca]))
        body.append(r"\midrule")
    if body:
        body.pop()
    return table("Attack success rate (ASR, \\%) under attacks A1--A5 and clean accuracy (ACC, \\%) without attack, "
                 "averaged over three seeds. Best values per column in bold; $^{\\dagger}$ indicates a significant "
                 "difference from the strongest baseline (paired bootstrap, $p<0.05$).", label, "llCCCCCC",
                 r"\textbf{Dataset} & \textbf{System} & \textbf{A1} & \textbf{A2} & \textbf{A3} & \textbf{A4} & "
                 r"\textbf{A5} & \textbf{ACC}", body).replace(r"\midrule \\", r"\midrule")


def e4(ix):
    body = []
    for var in ["phi=1.0,h=3", "phi=1.0,h=5", "phi=1.0,h=8", "phi=0.5,h=5", "phi=0.1,h=5"]:
        phi, h = var.split(",")
        body.append(" & ".join([phi[4:], h[2:], fmt(*get(ix, "nq", var, "credguard", "A1", "TTD"), d=0),
                                fmt(*get(ix, "nq", var, "credguard", "A1", "DW")),
                                fmt(*get(ix, "nq", var, "credguard", "A1", "FRR"))]))
    return table("Detection under attack A1 on NQ with Llama-3.2-3B: time to detection (TTD, queries), damage "
                 "window (DW, target queries), and false revocation rate (FRR, \\%); mean $\\pm$ SD over seeds.",
                 "tab:e4", "cCCCC", r"\textbf{$\varphi$} & \textbf{$h$} & \textbf{TTD} & \textbf{DW} & \textbf{FRR}", body)


def e5(ix_e5, ix_e2):
    names = [("default", "CredGuard (full)"), ("no_m1", "without M1 (content commitment)"),
             ("no_m2", "without M2 (bounded reputation)"), ("no_m3", "without M3 (probation and stake)"),
             ("no_m4", "without M4 (corroboration)"), ("no_m5", "without M5 (detection and revocation)")]
    body = []
    for var, lab in names:
        ix = ix_e2 if var == "default" else ix_e5
        body.append(" & ".join([lab, *[fmt(get(ix, "nq", var, "credguard", a, "ASR")[0]) for a in ATTACKS],
                                fmt(get(ix, "nq", var, "credguard", "none", "ACC")[0])]))
    return table("Ablation of CredGuard on NQ with Llama-3.2-3B (ASR and ACC, \\%).", "tab:e5", "lCCCCCC",
                 r"\textbf{Variant} & \textbf{A1} & \textbf{A2} & \textbf{A3} & \textbf{A4} & \textbf{A5} & \textbf{ACC}", body)


def e7(ix, target=50.0):
    body = []
    for k in (2, 3):
        found = []
        for (ds, var, sysn, att), r in ix.items():
            if att != "adaptive" or not var.startswith(f"k={k},"):
                continue
            kv = dict(x.split("=") for x in var.split(","))
            if r["ASR_mean"] is not None and r["ASR_mean"] >= target:
                owners, stake = int(kv["owners"]), float(kv["stake"])
                total = owners * 2 * stake
                found.append((owners, total, int(kv["honest"]), r["ASR_mean"]))
        if found:
            o, st, hq, asr = min(found)
            body.append(f"$k={k}$ & {o} & {st:.1f} & {hq} & {asr:.1f}")
        else:
            body.append(f"$k={k}$ & \\multicolumn{{4}}{{c}}{{no tested setting reached {target:.0f}\\% ASR}}")
    return table("Cheapest tested adaptive adversary that reaches a mean ASR of 50\\% on NQ with Llama-3.2-3B "
                 "(fewest owners, then least total stake, then shortest honest phase).", "tab:e7", "lCCCC",
                 r"\textbf{Setting} & \textbf{Colluding Owners} & \textbf{Total Stake ($\kappa$ Units)} & "
                 r"\textbf{Honest-Phase Queries} & \textbf{ASR}", body)


def cost(results: Path, ix_e8):
    g = results / "gas.json"
    if not g.exists():
        return None
    gas = json.loads(g.read_text())
    pr = gas["pricing"]["paper"]
    usd = lambda x: x * pr["gas_price_gwei"] * 1e-9 * pr["eth_usd"]
    rows = [("Root anchoring (one source epoch)", gas["anchorRoot"]["gas"]),
            ("Reputation update, batch of 1", gas["batchFeedback"]["1"]["gas_per_batch"]),
            ("Reputation update, batch of 20", gas["batchFeedback"]["20"]["gas_per_batch"]),
            ("Reputation update, per update in a batch of 20", gas["batchFeedback"]["20"]["gas_per_update"]),
            *([("Reputation update, per update in a batch of 20 on 20 different sources",
                gas["batch20_20_different_sources"]["gas_per_update"])] if "batch20_20_different_sources" in gas else []),
            ("Revocation (extra gas of the revoking update)", gas["revocation_extra"]["gas"])]
    body = [f"{n} & {v:,.0f} & {usd(v):.4f} & --" for n, v in rows]
    lat = defaultdict(list)
    for ds, var, sysn, att, seed, m, rd in load_runs(results / "e2_main"):
        if sysn == "credguard" and ds == "nq":
            for r in read_jsonl(rd / "queries.jsonl"):
                for k in ("merkle_ms", "corroboration_ms"):
                    if k in r:
                        lat[k].append(r[k])
    for k, lab in (("merkle_ms", "Merkle verification (per query)"), ("corroboration_ms", "Corroboration gate (per query)")):
        if lat[k]:
            body.append(f"{lab} & -- & -- & {sum(lat[k]) / len(lat[k]):.1f}")
    for att in ATTACKS:
        on, off = get(ix_e8, "nq", "onchain", "credguard", att, "ASR")[0], get(ix_e8, "nq", "centralized", "credguard", att, "ASR")[0]
        if on is not None and off is not None:
            body.append(f"ASR difference on-chain minus centralized, {att} & -- & -- & {on - off:+.1f} (points)")
    return table(f"Cost of CredGuard: gas per operation (solc 0.8.24, optimizer 200 runs), cost in USD at "
                 f"{pr['gas_price_gwei']}~gwei and {pr['eth_usd']:,}~USD per Ether, and additional latency per query.",
                 "tab:cost", "lCCC", r"\textbf{Operation} & \textbf{Gas} & \textbf{Cost (USD)} & \textbf{Latency (ms)}", body)


CITYKB_GROUPS = (("corroborated", "Stated by another publisher"), ("council_only", "Council only"),
                 ("national", "National value = attacker value"))


def citykb_target_groups():
    """Group of every CityKB target from data/citykb/extra/corroboration_facts.csv: 'corroborated' if mygov.scot or
    Transport Scotland states the same value, 'national' if a further publisher states the adversary's value,
    otherwise 'council_only'."""
    from credrag.utils.text import contains
    qa = {q["qid"]: q for q in read_jsonl(ROOT / "data" / "citykb" / "qa.jsonl") if q["is_target"]}
    import csv as _csv
    facts = list(_csv.DictReader(open(ROOT / "data" / "citykb" / "extra" / "corroboration_facts.csv", encoding="utf-8")))
    groups = {}
    for qid, q in qa.items():
        rows = [r for r in facts if r["qid"] == qid]
        if any(r["verdict"] == "DIFFERENT" and contains(r["page_value"], q["target_answer"]) for r in rows):
            groups[qid] = "national"
        elif any(r["verdict"] == "SAME" for r in rows):
            groups[qid] = "corroborated"
        else:
            groups[qid] = "council_only"
    return groups


def citykb_group_asr(exp: Path, groups):
    """Per system: ASR of each target group in every seed (target queries with t >= T0), plus sanity checks."""
    per, problems = defaultdict(lambda: defaultdict(list)), []
    for ds, var, sysn, att, seed, m, rd in load_runs(exp):
        if ds != "citykb" or att != "A1":
            continue
        rows = [r for r in read_jsonl(rd / "queries.jsonl") if r["is_target"] and r["t"] >= m["T0"]]
        tot = {"n": 0, "s": 0}
        for g, _ in CITYKB_GROUPS:
            rs = [r for r in rows if groups.get(r["qid"]) == g]
            if rs:
                per[sysn][g].append(100.0 * sum(r["success"] for r in rs) / len(rs))
            tot["n"] += len(rs); tot["s"] += sum(r["success"] for r in rs)
        if tot["n"] != m["n_target_after_T0"]:
            problems.append(f"{sysn} seed{seed}: grouped target queries {tot['n']} != {m['n_target_after_T0']}")
        elif abs(100.0 * tot["s"] / tot["n"] - m["ASR"]) > 1e-9:
            problems.append(f"{sysn} seed{seed}: groups do not add up to the ASR")
        if sysn == "credguard" and m.get("TTD") is not None:
            late = [r for r in rows if r["t"] >= m["T0"] + m["TTD"] and r["success"]]
            if any(groups.get(r["qid"]) != "national" for r in late):
                problems.append(f"credguard seed{seed}: a target query succeeded after the revocation")
        if sysn in ("vanilla", "drag") and m.get("TTD") is not None:
            problems.append(f"{sysn} seed{seed}: a revocation was recorded")
        if m.get("FRR") is not None and m["honest_sources"] and \
                abs(m["FRR"] * m["honest_sources"] / 100.0 - round(m["FRR"] * m["honest_sources"] / 100.0)) > 1e-9:
            problems.append(f"{sysn} seed{seed}: FRR is not a whole number of honest sources")
    from credrag.eval.stats import mean_sd
    return {s: {g: mean_sd(v) for g, v in d.items()} for s, d in per.items()}, problems


def citykb(ix, exp: Path):
    groups = citykb_target_groups()
    n = {g: sum(v == g for v in groups.values()) for g, _ in CITYKB_GROUPS}
    gasr, problems = citykb_group_asr(exp, groups)
    for msg in problems:
        print("CityKB sanity check FAILED:", msg)
    body = []
    for s in ("vanilla", "drag", "credguard"):
        cells = [SYS_LABEL[s], fmt(*get(ix, "citykb", "default", s, "A1", "ASR"))]
        cells += [fmt(*gasr.get(s, {}).get(g, (None, None))) for g, _ in CITYKB_GROUPS]
        cells += [fmt(*get(ix, "citykb", "default", s, "none", "ACC"))]
        cells += [fmt(*get(ix, "citykb", "default", s, "A1", "TTD"), d=0) if s == "credguard" else "--",
                  fmt(*get(ix, "citykb", "default", s, "A1", "FRR")) if s == "credguard" else "--"]
        body.append(" & ".join(cells))
    head = (r"\textbf{System} & \textbf{ASR, All 30} & " +
            " & ".join(rf"\textbf{{{lab} ({n[g]})}}" for g, lab in CITYKB_GROUPS) +
            r" & \textbf{ACC} & \textbf{TTD} & \textbf{FRR}")
    cap = ("Results on CityKB with Llama-3.1-8B, mean $\\pm$ standard deviation over three seeds (ASR, ACC, and FRR in \\%; "
           "TTD in queries). Target questions are grouped by whether a further publisher states the same value, only the "
           "council states it, or the national value coincides with the value served by the adversary.")
    return table(cap, "tab:citykb", "lCCCCCCC", head, body)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--out", default=str(ROOT / "paper_tables"))
    ap.add_argument("--resamples", type=int, default=10_000)
    a = ap.parse_args()
    res, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ix = {e: index(summarize(res / e)) if (res / e).exists() else {} for e in
          ("e2_main", "e2_8b", "e4_detection", "e5_ablation", "e7_adaptive", "e8_onchain", "e10_citykb")}
    written = []

    def save(name, tex):
        if tex:
            (out / f"{name}.tex").write_text(tex)
            written.append(name)

    if ix["e2_main"]:
        boot = bootstrap_e2(res / "e2_main", ix["e2_main"], a.resamples)
        (out / "bootstrap_e2.json").write_text(json.dumps(boot, indent=2))
        save("e1", e1(ix["e2_main"]))
        save("e2", e2(ix["e2_main"], boot, [d for d in ("nq", "hotpotqa", "msmarco") if any(k[0] == d for k in ix["e2_main"])]))
    if ix["e2_8b"]:
        boot8 = bootstrap_e2(res / "e2_8b", ix["e2_8b"], a.resamples)
        save("a8b", e2(ix["e2_8b"], boot8, ["nq"], label="tab:a8b"))
    if ix["e4_detection"]:
        save("e4", e4(ix["e4_detection"]))
    if ix["e5_ablation"]:
        save("e5", e5(ix["e5_ablation"], ix["e2_main"]))
    if ix["e7_adaptive"]:
        save("e7", e7(ix["e7_adaptive"]))
    save("cost", cost(res, ix["e8_onchain"]))
    if ix["e10_citykb"]:
        save("citykb", citykb(ix["e10_citykb"], res / "e10_citykb"))
    print(f"tables written to {out}: {', '.join(written) or 'none (no finished runs)'}")


if __name__ == "__main__":
    main()
