"""Aggregate E1 results and apply the pre-registered criteria of config.json.

    python summarize.py        # writes results/summary.json and results/summary.md
"""
from __future__ import annotations

import json

import numpy as np

from common import load_config, results_dir


def verdict_gain(a, b, crit):
    """Paired over seeds: does B beat A?"""
    a, b = np.asarray(a), np.asarray(b)
    ma, mb = a.mean(), b.mean()
    d = a - b
    sd = d.std(ddof=1) if len(d) > 1 else float("nan")
    rel = (ma - mb) / ma
    if mb >= ma:
        v = "REFUTED (no improvement)"
    elif rel >= crit["H_gain_min_rel_improvement"] and len(d) > 1 and (ma - mb) >= crit["H_gain_min_gap_in_diff_std"] * sd:
        v = "CONFIRMED"
    else:
        v = "INCONCLUSIVE"
    return {"mean_A": ma, "mean_B": mb, "rel_improvement": rel, "paired_diff_std": sd, "verdict": v}


def main():
    cfg = load_config()
    rdir = results_dir(cfg)
    crit = cfg["criteria"]
    seeds = cfg["training"]["seeds"]
    R = {}
    for m in cfg["models"]["list"]:
        R[m] = []
        for s in seeds:
            f = rdir / f"{m}_seed{s}.json"
            if f.exists():
                R[m].append(json.loads(f.read_text()))
    missing = {m: len(seeds) - len(v) for m, v in R.items() if len(v) < len(seeds)}
    out = {"seeds": seeds, "missing": missing, "models": {}}
    for m, rs in R.items():
        if not rs:
            continue
        e = np.array([r["test_rel_l2_mean"] for r in rs])
        out["models"][m] = {"n_seeds": len(rs), "n_params": rs[0]["n_params"],
                            "test_rel_l2_mean": float(e.mean()), "test_rel_l2_std": float(e.std(ddof=1)) if len(e) > 1 else None,
                            "per_seed": e.tolist(),
                            "train_time_s_mean": float(np.mean([r["train_time_s"] for r in rs])),
                            "infer_ms_per_sample_mean": float(np.mean([r["infer_ms_per_sample"] for r in rs]))}
    if not missing:
        err = {m: [r["test_rel_l2_mean"] for r in sorted(R[m], key=lambda r: r["seed"])] for m in R}
        sf = R[crit["warp_model"]]
        disp_std = float(np.mean([r["warp"]["max_centre_disp_std"] for r in sf]))
        w1 = ("CONFIRMED (warp varies)" if disp_std >= crit["W1_warp_varies_confirm_min_disp_std"]
              else "REFUTED (warp inert)" if disp_std < crit["W1_warp_inert_refute_max_disp_std"] else "INCONCLUSIVE")
        rc = float(np.mean([r["posthoc_warp_off_rel_change"] for r in sf]))
        w2 = ("CONFIRMED (warp used)" if rc >= crit["W2_warp_used_confirm_min_rel_change"]
              else "REFUTED (warp unused)" if rc < crit["W2_warp_unused_refute_max_rel_change"] else "INCONCLUSIVE")
        out["criteria"] = {
            "W1": {"statistic_max_centre_disp_std_mean_over_seeds": disp_std, "verdict": w1},
            "W2": {"statistic_posthoc_rel_change_mean_over_seeds": rc, "verdict": w2},
            **{k: verdict_gain(err[a], err[b], crit) for k, (a, b) in crit["pairs"].items()},
            "encoder_input_mean_a_std_over_inputs": sf[0]["warp"]["encoder_input_mean_a"]["std_over_inputs"],
        }
        conv = {}
        for m, rs in R.items():
            h = [r["history"] for r in rs]
            if len(h[0]) >= 150:
                v120 = np.mean([x[119]["val_rel_l2"] for x in h]); v150 = np.mean([x[149]["val_rel_l2"] for x in h])
                conv[m] = {"val_ep120": v120, "val_ep150": v150, "rel_change": (v120 - v150) / v120}
        out["convergence"] = conv
    (rdir / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    lines = ["# E2 summary", "", f"seeds: {seeds}; missing: {missing or 'none'}", "",
             "| model | params | test rel L2 (mean ± std) | train s | infer ms/sample |", "|---|---|---|---|---|"]
    for m, d in out["models"].items():
        sd = f"{d['test_rel_l2_std']:.3e}" if d["test_rel_l2_std"] is not None else "n/a"
        lines.append(f"| {m} | {d['n_params']} | {d['test_rel_l2_mean']:.3e} ± {sd} | {d['train_time_s_mean']:.0f} | {d['infer_ms_per_sample_mean']:.3f} |")
    if "criteria" in out:
        c = out["criteria"]
        lines += ["", f"- W1 warp varies: max centre-displacement std = {c['W1']['statistic_max_centre_disp_std_mean_over_seeds']:.2e} -> {c['W1']['verdict']}",
                  f"- W2 warp used: post-hoc warp-off relative change = {c['W2']['statistic_posthoc_rel_change_mean_over_seeds']:.2%} -> {c['W2']['verdict']}",
                  f"- H1 correction vs fno_bc: rel improvement {c['H1_correction_beats_fno_bc']['rel_improvement']:.2%} -> {c['H1_correction_beats_fno_bc']['verdict']}",
                  f"- H2 warp vs no warp: rel improvement {c['H2_warp_beats_no_warp']['rel_improvement']:.2%} -> {c['H2_warp_beats_no_warp']['verdict']}",
                  f"- encoder input (spatial mean of a): std over test inputs = {c['encoder_input_mean_a_std_over_inputs']:.3e}"]
    (rdir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
