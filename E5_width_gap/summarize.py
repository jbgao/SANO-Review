"""Summarise E5: per-cell means, the PCA floor (design check D1), and the pre-registered verdicts.
Works on partial results. Writes results/summary.json and results/summary.md."""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from common import load_config, load_data, pca_floor, results_dir


def verdict(a, b, crit):
    """Paired over seeds: does B beat A? Same rule as E1-E4, with this experiment's thresholds."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ma, mb = a.mean(), b.mean()
    sd = (a - b).std(ddof=1) if len(a) > 1 else float("nan")
    rel = (ma - mb) / ma
    if mb >= ma:
        v = "REFUTED (no improvement)"
    elif rel >= crit["H_min_rel_improvement"] and len(a) > 1 and (ma - mb) >= crit["H_min_gap_in_diff_std"] * sd:
        v = "CONFIRMED"
    else:
        v = "INCONCLUSIVE"
    return {"mean_A": float(ma), "mean_B": float(mb), "rel_improvement": float(rel), "paired_diff_std": float(sd),
            "gap_in_diff_std": float((ma - mb) / sd) if sd and sd > 0 else None,
            "B_better_seeds": int(np.sum(b < a)), "n_seeds": int(len(a)), "verdict": v}


def main():
    cfg = load_config()
    rd = results_dir(cfg)
    crit = cfg["criteria"]
    seeds = cfg["training"]["seeds"]
    runs = defaultdict(dict)                      # (model, r, eps) -> {seed: err}
    extra = defaultdict(dict)
    for f in sorted(rd.glob("*_seed*.json")):
        j = json.loads(f.read_text())
        key = (j["model"], j["r"], j["eps"])
        runs[key][j["seed"]] = j["test_rel_l2_mean"]
        if j["model"] == "sano_r1":
            extra[key][j["seed"]] = (j.get("eta_s_corr"), j.get("eta_s_mean_abs_diff"))
    eps_list = cfg["data"]["eps_list"]
    primary_eps = 0.01 if 0.01 in eps_list else min(eps_list)

    floors = {}
    for eps in eps_list:
        d = load_data(cfg, eps)
        floors[eps] = {r: pca_floor(d["u_train"], d["u_test"], r) for r in sorted(set(cfg["models"]["ranks"] + [1, 2]))}

    def full(key):
        return key in runs and all(s in runs[key] for s in seeds)

    def vec(key):
        return [runs[key][s] for s in seeds]

    verdicts = {}
    for eps in eps_list:
        lin = [k for k in runs if k[2] == eps and k[0] in ("pca_net", "deeponet") and k[1] <= crit.get("H_max_linear_rank", 32) and full(k)]
        if not lin:
            continue
        best = min(lin, key=lambda k: np.mean(vec(k)))
        for b_model, label in (("sano_r1", "H_A"), ("fno_coord", "H_B")):
            kb = (b_model, 0, eps)
            if not full(kb):
                continue
            tag = f"{label}_eps{eps}" + (" (primary)" if label == "H_A" and eps == primary_eps else "")
            if label == "H_B" and eps != primary_eps:
                tag += " (not pre-registered; descriptive)"
            v = verdict(vec(best), vec(kb), crit)
            v["best_linear"] = f"{best[0]} r={best[1]}"
            verdicts[tag] = v

    d1 = floors[primary_eps].get(16)
    d1_pass = d1 is not None and d1 >= crit["D1_min_pca_floor"]

    summary = {"cells": {f"{k[0]}|r={k[1]}|eps={k[2]}": {"seeds": sorted(v), "mean": float(np.mean(list(v.values()))),
                                                         "std": float(np.std(list(v.values()), ddof=1)) if len(v) > 1 else None}
                         for k, v in sorted(runs.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1]))},
               "pca_floor": {str(e): {str(r): v for r, v in fl.items()} for e, fl in floors.items()},
               "D1": {"eps": primary_eps, "pca_floor_r16": d1, "threshold": crit["D1_min_pca_floor"], "pass": d1_pass},
               "verdicts": verdicts,
               "sano_eta": {f"eps={k[2]}": {str(s): v for s, v in e.items()} for k, e in extra.items()}}
    (rd / "summary.json").write_text(json.dumps(summary, indent=1))

    L = ["# E5 summary (transport width family)", "",
         f"Design check D1 (PCA floor, r=16, eps={primary_eps}): {d1:.3f} vs threshold {crit['D1_min_pca_floor']} -> {'PASS' if d1_pass else 'FAIL (E5 uninformative)'}" if d1 is not None else "D1: n/a",
         "", "## PCA floor (best possible mean relative error of any rank-r linear decoder on the train-PCA subspace)", "",
         "| eps | " + " | ".join(f"r={r}" for r in sorted(floors[eps_list[0]])) + " |",
         "|---|" + "---|" * len(floors[eps_list[0]])]
    for e in eps_list:
        L.append(f"| {e} | " + " | ".join(f"{floors[e][r]:.3f}" for r in sorted(floors[e])) + " |")
    L += ["", "## Test relative L2 (mean ± sd over seeds)", "", "| model | r | eps | n seeds | mean | sd |", "|---|---|---|---|---|---|"]
    for k, v in sorted(runs.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1])):
        vals = list(v.values())
        sd = f"{np.std(vals, ddof=1):.4f}" if len(vals) > 1 else "n/a"
        L.append(f"| {k[0]} | {k[1] or '-'} | {k[2]} | {len(vals)} | {np.mean(vals):.4f} | {sd} |")
    L += ["", "## Verdicts (pre-registered rule: rel. improvement >= "
          f"{crit['H_min_rel_improvement']:.0%} and gap >= {crit['H_min_gap_in_diff_std']}x paired sd)", ""]
    for t, v in verdicts.items():
        g = f"{v['gap_in_diff_std']:.2f}" if v["gap_in_diff_std"] is not None else "n/a"
        L.append(f"- {t}: B vs best linear ({v['best_linear']}): A {v['mean_A']:.4f}, B {v['mean_B']:.4f}, "
                 f"rel improvement {v['rel_improvement']:.1%}, gap {g}x paired sd, B better on {v['B_better_seeds']}/{v['n_seeds']} seeds -> {v['verdict']}")
    if extra:
        L += ["", "## sano_r1 learned warp parameter vs true shift (exploratory)", ""]
        for k, e in sorted(extra.items(), key=lambda kv: kv[0][2]):
            cs = [x[0] for x in e.values() if x[0] is not None]
            L.append(f"- eps={k[2]}: corr(eta, s) mean {np.mean(cs):.3f} over {len(cs)} seeds")
    (rd / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
