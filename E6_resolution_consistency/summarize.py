"""E6 summary: pre-registered verdict on first-order discretisation consistency (Theorem 5.2) and the
descriptive tables. Writes results/summary.md and results/summary.json.   python summarize.py"""
from __future__ import annotations

import json

import numpy as np

from common import SMOKE, load_config, results_dir


def main():
    cfg = load_config()
    rdir = results_dir(cfg)
    cr = cfg["criteria"]
    out, lines = {}, []
    for model in cfg["models"]["list"]:
        runs = [json.loads(p.read_text()) for p in sorted(rdir.glob(f"{model}_seed*.json"))]
        if not runs:
            continue
        out[model] = {"n_seeds": len(runs), "seeds": [r["seed"] for r in runs],
                      "slope_inf": [r["slope_inf"] for r in runs], "slope_l2": [r["slope_l2"] for r in runs],
                      "slope_inf_last3": [r["slope_inf_last3"] for r in runs],
                      "pairs": [r["pairs"] for r in runs],
                      "test_rel_l2_mean_E2_split": [r["test_rel_l2_mean_E2_split"] for r in runs],
                      "error_vs_fd_truth": [r["error_vs_fd_truth"] for r in runs]}
    verdict = None
    pm = cr["primary_model"]
    if pm in out:
        s = np.array(out[pm]["slope_inf"])
        d0 = np.array([p[0]["d_inf_mean"] for p in out[pm]["pairs"]])
        d4 = np.array([p[-1]["d_inf_mean"] for p in out[pm]["pairs"]])
        no_conv = bool(np.any(d4 >= d0))
        if np.any(s < cr["H_refute_max_slope_any_seed"]) or no_conv:
            verdict = "REFUTED"
        elif np.all(s >= cr["H_confirm_min_slope_every_seed"]) and len(s) == len(cfg["training"]["seeds"]):
            verdict = "CONFIRMED"
        else:
            verdict = "INCONCLUSIVE"
        out["verdict"] = {"claim": cr["primary"], "model": pm, "verdict": verdict, "slopes_inf": s.tolist(),
                          "no_convergence_rule_fired": no_conv}

    lines.append(f"# E6 summary {'(SMOKE)' if SMOKE else ''}\n")
    if verdict:
        lines.append(f"**Primary ({pm}, sup-norm slope p of d_k against h_k, five consecutive pairs 33..513 vs next): "
                     f"{verdict}.** Rule: confirmed if p >= {cr['H_confirm_min_slope_every_seed']} on every seed; "
                     f"refuted if p < {cr['H_refute_max_slope_any_seed']} on any seed or d_4 >= d_0.\n")
    for model, o in out.items():
        if model == "verdict":
            continue
        lines.append(f"## {model} ({o['n_seeds']} seeds)\n")
        lines.append("| seed | slope p (sup) | slope p (l2) | slope p (sup, last 3) | E2-split test rel L2 |")
        lines.append("|---|---|---|---|---|")
        for i, sd in enumerate(o["seeds"]):
            lines.append(f"| {sd} | {o['slope_inf'][i]:.2f} | {o['slope_l2'][i]:.2f} | {o['slope_inf_last3'][i]:.2f} | "
                         f"{o['test_rel_l2_mean_E2_split'][i]:.4e} |")
        lines.append("")
        res = [p["n"] for p in o["pairs"][0]]
        lines.append("Mean over seeds of d_k (relative sup-norm difference between resolution n and 2n-1):\n")
        lines.append("| n -> 2n-1 | d_k (sup) | d_k (l2) | d_k / h_k (sup) |")
        lines.append("|---|---|---|---|")
        for k, n in enumerate(res):
            di = np.mean([p[k]["d_inf_mean"] for p in o["pairs"]])
            dl = np.mean([p[k]["d_l2_mean"] for p in o["pairs"]])
            h = o["pairs"][0][k]["h"]
            lines.append(f"| {n} -> {o['pairs'][0][k]['n_next']} | {di:.3e} | {dl:.3e} | {di / h:.3e} |")
        lines.append("")
        lines.append("Error against finite-difference solutions (mean over seeds of the mean relative L2):\n")
        lines.append("| n | rel L2 vs FD |")
        lines.append("|---|---|")
        for n in o["error_vs_fd_truth"][0]:
            e = np.mean([t[n]["rel_l2_mean"] for t in o["error_vs_fd_truth"]])
            lines.append(f"| {n} | {e:.3e} |")
        lines.append("")
    (rdir / "summary.json").write_text(json.dumps(out, indent=1))
    (rdir / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
