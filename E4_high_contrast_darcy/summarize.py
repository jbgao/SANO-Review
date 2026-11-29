"""Aggregate E4 results and apply the pre-registered criteria of config.json.

    python summarize.py        # writes results/summary.json and results/summary.md (works on partial results)
"""
from __future__ import annotations

import json

import numpy as np

from common import load_config, results_dir
from e4_run import all_jobs, job_name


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
    return {"mean_A": float(ma), "mean_B": float(mb), "rel_improvement": float(rel), "paired_diff_std": float(sd),
            "gap_in_diff_std": float((ma - mb) / sd) if sd and sd > 0 else None,
            "B_better_on_seeds": int((d > 0).sum()), "n_seeds": int(len(d)), "verdict": v}


def main():
    cfg = load_config()
    rdir = results_dir(cfg)
    crit = cfg["criteria"]
    seeds = cfg["training"]["seeds"]
    R, missing = {}, []
    for m, n, lr, s in all_jobs(cfg):
        f = rdir / f"{job_name(m, n, lr, s)}.json"
        if f.exists():
            R.setdefault((m, n, lr), {})[s] = json.loads(f.read_text())
        else:
            missing.append(job_name(m, n, lr, s))

    def errs(m, n, lr, key="test_rel_l2_mean"):
        rs = R.get((m, n, lr), {})
        if len(rs) < len(seeds):
            return None
        return [rs[s][key] for s in seeds]

    cells = {}
    for (m, n, lr), rs in sorted(R.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
        e = np.array([r["test_rel_l2_mean"] for r in rs.values()])
        h = [r["history"] for r in rs.values()]
        conv = None
        if all(len(x) >= 150 for x in h):
            v120 = np.mean([x[119]["val_rel_l2"] for x in h]); v150 = np.mean([x[149]["val_rel_l2"] for x in h])
            conv = float((v120 - v150) / v120)
        cell = {"model": m, "n_train": n, "lr": lr, "n_seeds": len(rs), "n_params": next(iter(rs.values()))["n_params"],
                "test_mean": float(e.mean()), "test_std": float(e.std(ddof=1)) if len(e) > 1 else None,
                "per_seed": {int(s): r["test_rel_l2_mean"] for s, r in rs.items()},
                "val_mean": float(np.mean([r["final_val_rel_l2"] for r in rs.values()])),
                "train_s_mean": float(np.mean([r["train_time_s"] for r in rs.values()])),
                "infer_ms_mean": float(np.mean([r["infer_ms_per_sample"] for r in rs.values()])),
                "val_change_ep120_150": conv}
        if m == "sano_f8":
            cell["warp_max_disp_std_mean"] = float(np.mean([r["warp"]["max_disp_std"] for r in rs.values()]))
            cell["posthoc_warp_off_rel_change_mean"] = float(np.mean([r["posthoc_warp_off_rel_change"] for r in rs.values()]))
        cells[f"{m}|n{n}|lr{lr:g}"] = cell

    verdicts = {}
    for h in [crit["primary"]] + crit["secondary"]:
        a, b = errs(h["A"], h["n_train"], h["lr"]), errs(h["B"], h["n_train"], h["lr"])
        verdicts[h["name"]] = verdict_gain(a, b, crit) if a and b else {"verdict": "PENDING (missing results)"}
    tc = crit["tuned_check"]
    chosen = {}
    for m in (tc["A"], tc["B"]):
        vals = {lr: errs(m, tc["n_train"], lr, "final_val_rel_l2") for lr in tc["lrs"]}
        if all(v is not None for v in vals.values()):
            chosen[m] = min(tc["lrs"], key=lambda lr: np.mean(vals[lr]))
    if len(chosen) == 2:
        v = verdict_gain(errs(tc["A"], tc["n_train"], chosen[tc["A"]]), errs(tc["B"], tc["n_train"], chosen[tc["B"]]), crit)
        v["chosen_lr"] = chosen
        verdicts[tc["name"]] = v
    else:
        verdicts[tc["name"]] = {"verdict": "PENDING (missing results)"}

    out = {"seeds": seeds, "n_missing": len(missing), "missing": missing, "cells": cells, "verdicts": verdicts,
           "primary": crit["primary"]["name"]}
    (rdir / "summary.json").write_text(json.dumps(out, indent=1))

    lines = ["# E4 summary (high-contrast Darcy 33x33; test = mean rel L2 over 64 inputs, final epoch)", "",
             f"seeds {seeds}; missing jobs: {len(missing)}", "",
             "| model | n_train | lr | params | test mean ± std | val | val change ep120-150 | train s | infer ms |",
             "|---|---|---|---|---|---|---|---|---|"]
    for c in cells.values():
        sd = f"{c['test_std']:.2e}" if c["test_std"] is not None else "n/a"
        cv = f"{c['val_change_ep120_150']:.1%}" if c["val_change_ep120_150"] is not None else "n/a"
        lines.append(f"| {c['model']} | {c['n_train']} | {c['lr']:g} | {c['n_params']} | {c['test_mean']:.3e} ± {sd} | "
                     f"{c['val_mean']:.3e} | {cv} | {c['train_s_mean']:.0f} | {c['infer_ms_mean']:.2f} |")
    lines += ["", "## Verdicts (pre-registered; primary = " + crit["primary"]["name"] + ")", ""]
    for k, v in verdicts.items():
        if "rel_improvement" in v:
            extra = f", chosen lr {v['chosen_lr']}" if "chosen_lr" in v else ""
            g = f"{v['gap_in_diff_std']:.2f}" if v["gap_in_diff_std"] is not None else "n/a"
            lines.append(f"- {k}: B vs A rel improvement {v['rel_improvement']:.2%}, gap {g}x paired std, "
                         f"B better on {v['B_better_on_seeds']}/{v['n_seeds']} seeds -> {v['verdict']}{extra}")
        else:
            lines.append(f"- {k}: {v['verdict']}")
    warp = [c for c in cells.values() if c["model"] == "sano_f8"]
    if warp:
        lines += ["", "Warp diagnostics (sano_f8): " + "; ".join(
            f"n{c['n_train']}: disp std {c['warp_max_disp_std_mean']:.2e}, warp-off +{c['posthoc_warp_off_rel_change_mean']:.0%}" for c in warp)]
    (rdir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
