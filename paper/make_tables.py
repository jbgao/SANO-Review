r"""Tables of the paper (JMLR). One function per table; run as  make_tables.py [name ...].

tab_results: Table 2 of the paper. Test relative L2 error (x 1e-2, mean +- sd over 5 seeds) on Darcy flow at 33x33
for fno_bc, SANO without warp and SANO, read from the per-seed result files of the two reportable experiments
(E2 smooth n=512; E4 high-contrast n=128/512/1024, lr 1e-3), plus the two pre-registered verdicts recomputed from the
same files with the experiments' own rule and thresholds (config.json "criteria"): the correction (SANO w/o warp vs
fno_bc) and the warp (SANO vs SANO w/o warp). The helper's bolding is switched off: the table's verdicts are the
pre-registered ones, not a second post-hoc test.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tables as T  # noqa: E402

EXP = HERE.parent
E2 = EXP / "E2_smooth_darcy"
E4 = EXP / "E4_high_contrast_darcy"
SEEDS = range(5)
MODELS = {"fno_bc": "fno_bc", "sano_f8_no_warp": "SANO w/o warp", "sano_f8": "SANO"}   # labels as in figstyle SERIES


def _load_runs():
    rows, sources = [], []
    for m, lab in MODELS.items():
        for s in SEEDS:
            f = E2 / "results" / f"{m}_seed{s}.json"
            rows.append(dict(problem="smooth", n=512, method=lab, seed=s,
                             err=100 * json.loads(f.read_text())["test_rel_l2_mean"]))
            sources.append(f)
    for n in (128, 512, 1024):
        for m, lab in MODELS.items():
            for s in SEEDS:
                f = E4 / "results" / f"{m}_n{n}_lr0.001_seed{s}.json"
                rows.append(dict(problem="high-contrast", n=n, method=lab, seed=s,
                                 err=100 * json.loads(f.read_text())["test_rel_l2_mean"]))
                sources.append(f)
    return pd.DataFrame(rows), sources


def _criteria(cfg_path):
    c = json.loads(cfg_path.read_text())["criteria"]
    return c["H_gain_min_rel_improvement"], c["H_gain_min_gap_in_diff_std"]


def _verdict(a, b, min_rel, min_gap):
    """Pre-registered rule (paired by seed): does B beat A?  Same code path as the experiments' summarize.py."""
    a, b = np.asarray(a), np.asarray(b)
    ma, mb = a.mean(), b.mean()
    sd = (a - b).std(ddof=1)
    if mb >= ma:
        return "refuted"
    if (ma - mb) / ma >= min_rel and (ma - mb) >= min_gap * sd:
        return "confirmed"
    return "inconclusive"


def tab_results():
    df, sources = _load_runs()
    tab = T.results_table(df, rows=["problem", "n"], method="method", metrics=["err"],
                          methods=list(MODELS.values()), lower_is_better=True, decimals=2,
                          bold_best=False, underline_second=False, test=None,
                          row_labels={"problem": "problem", "n": "$n$"})
    crit = {"smooth": _criteria(E2 / "config.json"), "high-contrast": _criteria(E4 / "config.json")}
    lines = tab["latex"].rstrip("\n").split("\n")
    out = []
    for line in lines:
        if line.startswith(r"\begin{tabular}{"):
            spec = line[len(r"\begin{tabular}{"):-1]
            out.append(r"\begin{tabular}{" + spec + "ll}")
        elif line.startswith("Problem") or line.startswith("problem"):
            out.append(line[:-len(r" \\")] + r" & correction & warp \\")
        elif line.endswith(r" \\") and "&" in line and not line.startswith(r"\\"):
            cells = [c.strip() for c in line[:-len(r" \\")].split("&")]
            prob = cells[0] or out_prob
            out_prob = prob
            n = int(cells[1])
            sel = lambda lab: df[(df.problem == prob) & (df.n == n) & (df.method == lab)].sort_values("seed")["err"].to_numpy()
            mr, mg = crit[prob]
            v1 = _verdict(sel("fno_bc"), sel("SANO w/o warp"), mr, mg)
            v2 = _verdict(sel("SANO w/o warp"), sel("SANO"), mr, mg)
            out.append(line[:-len(r" \\")] + f" & {v1} & {v2} " + r"\\")
        else:
            out.append(line)
    tab["latex"] = "\n".join(out) + "\n"
    paths = T.save_table(tab, HERE / "tab_results",
                         sources=[str(p.relative_to(HERE.parent)) for p in sources]
                         + [str((E2 / "config.json").relative_to(HERE.parent)),
                            str((E4 / "config.json").relative_to(HERE.parent))],
                         tag="reportable")
    print(tab["latex"])
    print("caption hint:", tab["caption_hint"])
    print("wrote", *[p.name for p in paths])


E5 = EXP / "E5_width_gap"
E5B = EXP / "E5b_width_gap_restarts"
K_RESTARTS = range(5)


def e5b_selected(stem, eps):
    """E5b: per seed, the restart with the lowest final TRAINING loss (test data never used); returns its test errors
    and the files read. Same rule as E5b_width_gap_restarts/summarize.py."""
    res = E5B / "results"
    errs, files = [], []
    for s in SEEDS:
        fs = [res / f"{stem}_eps{eps}_seed{s}_k{k}.json" for k in K_RESTARTS]
        ds = [json.loads(f.read_text()) for f in fs]
        errs.append(min(ds, key=lambda d: d["train_rel_l2_final"])["test_rel_l2_mean"])
        files += fs
    return np.array(errs), files


def tab_width():
    """Table 3: E5, the width gap in trained models (1D family of the separation proof).
    Per eps: PCA width floor at r=32 (results/summary.json), PCA-Net r=32, best DeepONet with r<=32, the rank-1 adaptive
    term (mean +- sd and the number of runs with test error < 0.05, descriptive), the rank-1 adaptive term under E5b's
    best-of-5 restart protocol (selected on training loss; x 1e-3), FNO with and without coordinates.
    All values read from the per-seed result files and summary.json; tag reportable."""
    res = E5 / "results"
    summ = json.loads((res / "summary.json").read_text())

    def errs(stem, eps):
        fs = [res / f"{stem}_eps{eps}_seed{s}.json" for s in SEEDS]
        return np.array([json.loads(f.read_text())["test_rel_l2_mean"] for f in fs]), fs

    def cell(v, d):
        return f"{v.mean():.{d}f}" + r"{\scriptsize$\pm$" + f"{v.std(ddof=1):.{d}f}" + "}"

    sources = [res / "summary.json"]
    rows, rbests = [], set()
    for eps in (0.04, 0.02, 0.01):
        floor = summ["pca_floor"][str(eps)]["32"]
        pca, f1 = errs("pca_net_r32", eps)
        don = {r: errs(f"deeponet_r{r}", eps) for r in (4, 8, 16, 32)}
        rbest = min(don, key=lambda r: don[r][0].mean())
        rbests.add(rbest)
        sano, f3 = errs("sano_r1", eps)
        fc, f4 = errs("fno_coord", eps)
        fn, f5 = errs("fno_nocoord", eps)
        sources += f1 + don[rbest][1] + f3 + f4 + f5
        ok = int((sano < 0.05).sum())
        sb, fb = e5b_selected("sano_r1", eps)
        sources += fb
        rows.append(f"{eps} & {floor:.3f} & {cell(pca, 3)} & {cell(don[rbest][0], 2)} & {cell(sano, 2)} [{ok}/5] & "
                    f"{1e3 * sb.mean():.1f}" + r"{\scriptsize$\pm$" + f"{1e3 * sb.std(ddof=1):.1f}" + "} & "
                    f"{1e3 * fc.mean():.1f}" + r"{\scriptsize$\pm$" + f"{1e3 * fc.std(ddof=1):.1f}" + "} & "
                    f"{1e3 * fn.mean():.1f}" + r"{\scriptsize$\pm$" + f"{1e3 * fn.std(ddof=1):.1f}" + "} " + r"\\")
    rlab = f"$r={rbests.pop()}$" if len(rbests) == 1 else r"best $r\le32$"
    lines = [r"\begin{tabular}{lccccccc}", r"\toprule",
             r" & floor & PCA-Net & DeepONet & SANO, rank 1 & SANO, best of 5 & FNO + coord. & FNO \\",
             r"$\varepsilon$ & $r=32$ & $r=32$ & " + rlab
             + r" & [runs $<0.05$] & ($\times10^{-3}$) & ($\times10^{-3}$) & ($\times10^{-3}$) \\",
             r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]
    tab = {"latex": "\n".join(lines) + "\n", "seeds": [len(SEEDS)], "test": None, "alpha": None, "wins": {}}
    paths = T.save_table(tab, HERE / "tab_width",
                         sources=[str(p.relative_to(HERE.parent)) for p in sources], tag="reportable")
    print(tab["latex"])
    print("wrote", *[p.name for p in paths])


if __name__ == "__main__":
    names = sys.argv[1:] or ["tab_results"]
    for nm in names:
        globals()[nm]()
