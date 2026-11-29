"""Summarise E5b: select, per (model, eps, seed), the restart with the lowest final TRAINING loss; then the
pre-registered verdicts on the selected runs, the selection check, and descriptive restart statistics.
Works on partial results (cells with missing restarts are listed and left out of the verdicts).
Writes results/summary.json and results/summary.md."""
from __future__ import annotations

import common  # noqa: F401  (caps BLAS threads before numpy is imported)

import json
from collections import defaultdict

import numpy as np

from common import arm_tag, load_config, load_data, pca_floor, results_dir


def verdict(a, b, crit):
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
    K = cfg["training"]["restarts"]
    arms = [tuple(a) for a in cfg["models"]["arms"]]
    eps_list = cfg["data"]["eps_list"]
    primary_eps = 0.01 if 0.01 in eps_list else min(eps_list)

    runs = defaultdict(dict)                     # (model, r, eps, seed) -> {restart: record}
    for f in sorted(rd.glob("*_k*.json")):
        j = json.loads(f.read_text())
        runs[(j["model"], j["r"], j["eps"], j["seed"])][j["restart"]] = j

    selected, incomplete = {}, []
    for (m, r) in arms:
        for eps in eps_list:
            for s in seeds:
                cell = runs.get((m, r, eps, s), {})
                if len(cell) < K:
                    incomplete.append(f"{arm_tag(m, r)} eps={eps} seed={s}: {len(cell)}/{K} restarts")
                    continue
                best = min(cell.values(), key=lambda j: j["train_rel_l2_final"])
                selected[(m, r, eps, s)] = best

    def vec(m, r, eps):
        if all((m, r, eps, s) in selected for s in seeds):
            return [selected[(m, r, eps, s)]["test_rel_l2_mean"] for s in seeds]
        return None

    verdicts, sel_check = {}, {}
    for eps in eps_list:
        lin = [(m, r) for (m, r) in arms if m in ("pca_net", "deeponet") and vec(m, r, eps) is not None]
        b = vec("sano_r1", 0, eps)
        if lin and b is not None:
            best = min(lin, key=lambda a: np.mean(vec(a[0], a[1], eps)))
            v = verdict(vec(best[0], best[1], eps), b, crit)
            v["best_linear"] = arm_tag(*best)
            verdicts[f"H_A_eps{eps}" + (" (primary)" if eps == primary_eps else "")] = v
            fc = vec("fno_coord", 0, eps)
            if fc is not None:
                vb = verdict(vec(best[0], best[1], eps), fc, crit)
                vb["best_linear"] = arm_tag(*best)
                verdicts[f"H_B_eps{eps} (descriptive, repeat of E5)"] = vb
            ok = int(np.sum(np.asarray(b) < crit["S_max_test_error"]))
            sel_check[str(eps)] = {"seeds_below": ok, "of": len(b), "pass": ok >= crit["S_min_seeds"]}

    # descriptive restart statistics for sano_r1
    rstats = {}
    for eps in eps_list:
        allj = [j for (m, r, e, s), cell in runs.items() if m == "sano_r1" and e == eps for j in cell.values()]
        if not allj:
            continue
        fail = [j for j in allj if j["train_rel_l2_final"] > crit["failure_train_loss"]]
        sep = None
        ok_runs = [j for j in allj if j["train_rel_l2_final"] <= crit["failure_train_loss"]]
        if fail and ok_runs:
            sep = bool(max(j["test_rel_l2_mean"] for j in ok_runs) < min(j["test_rel_l2_mean"] for j in fail))
        rstats[str(eps)] = {"runs": len(allj), "failed_runs": len(fail), "train_loss_separates_test": sep}

    floors = {}
    for eps in eps_list:
        d = load_data(cfg, eps)
        floors[eps] = {r: pca_floor(d["u_train"], d["u_test"], r) for r in (16, 32)}

    cells = {}
    for (m, r) in arms:
        for eps in eps_list:
            v = vec(m, r, eps)
            if v is not None:
                cells[f"{arm_tag(m, r)}|eps={eps}"] = {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else None,
                                                       "per_seed": v,
                                                       "selected_restarts": [selected[(m, r, eps, s)]["restart"] for s in seeds]}
    summary = {"selected_cells": cells, "verdicts": verdicts, "selection_check": sel_check, "sano_restart_stats": rstats,
               "pca_floor": {str(e): {str(r): x for r, x in f.items()} for e, f in floors.items()}, "incomplete": incomplete}
    (rd / "summary.json").write_text(json.dumps(summary, indent=1))

    L = ["# E5b summary (best of K restarts by training loss)", "",
         f"K = {K} restarts per (model, eps, seed); selection on final training loss only.", ""]
    if incomplete:
        L += [f"**Incomplete cells ({len(incomplete)}):** " + "; ".join(incomplete[:10]) + (" ..." if len(incomplete) > 10 else ""), ""]
    L += ["## Selected runs: test relative L2 (mean ± sd over seeds)", "", "| arm | eps | mean | sd | per seed | selected restart |", "|---|---|---|---|---|---|"]
    for k, c in cells.items():
        arm, eps = k.split("|")
        sd = f"{c['std']:.4f}" if c["std"] is not None else "n/a"
        L.append(f"| {arm} | {eps[4:]} | {c['mean']:.4f} | {sd} | {' '.join(f'{x:.4f}' for x in c['per_seed'])} | {c['selected_restarts']} |")
    L += ["", "PCA floor: " + "; ".join(f"eps={e}: r=16 {f[16]:.3f}, r=32 {f[32]:.3f}" for e, f in floors.items()), "",
          f"## Verdicts (pre-registered rule: rel. improvement >= {crit['H_min_rel_improvement']:.0%} and gap >= {crit['H_min_gap_in_diff_std']}x paired sd)", ""]
    for t, v in verdicts.items():
        g = f"{v['gap_in_diff_std']:.2f}" if v["gap_in_diff_std"] is not None else "n/a"
        L.append(f"- {t}: B vs best linear ({v['best_linear']}): A {v['mean_A']:.4f}, B {v['mean_B']:.4f}, rel improvement "
                 f"{v['rel_improvement']:.1%}, gap {g}x paired sd, B better on {v['B_better_seeds']}/{v['n_seeds']} seeds -> {v['verdict']}")
    L += ["", f"## Selection check (selected sano_r1 test error < {crit['S_max_test_error']} in >= {crit['S_min_seeds']} of 5 seeds)", ""]
    for e, c in sel_check.items():
        L.append(f"- eps={e}: {c['seeds_below']}/{c['of']} -> {'PASS' if c['pass'] else 'FAIL'}")
    L += ["", f"## sano_r1 restarts (exploratory; failed = final training loss > {crit['failure_train_loss']})", ""]
    for e, c in rstats.items():
        L.append(f"- eps={e}: {c['failed_runs']}/{c['runs']} restarts failed; training loss separates test errors of failed and "
                 f"successful restarts: {c['train_loss_separates_test']}")
    (rd / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
