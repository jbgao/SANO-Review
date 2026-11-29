"""Results-table helper used for the tables of the paper.

Builds a booktabs `tabular` from LONG-format results (one row per run): row keys (e.g. dataset, horizon or
resolution), a method column, a seed column and one column per metric. Cells show mean +- sd over seeds;
the best method per row and metric is bold, the second best underlined. Optionally, methods that are not
significantly different from the best (two-sided test over seeds) are marked as well, so a bold number is
not read as a win it is not.

Use in a project:
    import pandas as pd, tables as T
    df = pd.read_csv(RESULTS / "all_runs.csv")          # columns: dataset, horizon, method, seed, mse, mae
    tab = T.results_table(df, rows=["dataset", "horizon"], method="method", metrics=["mse", "mae"],
                          methods=["Ours", "Baseline A", "Baseline B"], lower_is_better=True, test="welch")
    T.save_table(tab, HERE / "tab_main", sources=[RESULTS / "all_runs.csv"])

Writes <name>_tabular.tex (the numbers; regenerate freely) and <name>_sources.json. The `table` environment
with its caption lives in <name>.tex in the paper sources, which \\input's the tabular.
Requires \\usepackage{booktabs} in main.tex.
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd


def _latex_escape(s) -> str:
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("$", r"\$")]:
        s = s.replace(a, b)
    return s


def _pvalue(a, b, test):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return None
    from scipy import stats
    if test == "welch":
        return float(stats.ttest_ind(a, b, equal_var=False).pvalue)
    if test == "wilcoxon":                       # paired by seed; needs equal seeds
        if len(a) != len(b) or np.allclose(a, b):
            return None
        return float(stats.wilcoxon(a, b).pvalue)
    raise ValueError(f"unknown test {test!r}")


def results_table(df: pd.DataFrame, rows, method: str, metrics, methods=None, seed: str = "seed",
                  lower_is_better=True, decimals=3, show_std=True, bold_best=True, underline_second=True,
                  test: str | None = None, alpha: float = 0.05, metric_labels=None, row_labels=None):
    """Return a dict with the LaTeX tabular and facts for the caption.

    rows: list of row-key columns (e.g. ["dataset", "horizon"]); the first key is printed once per block.
    metrics: list of metric columns; lower_is_better: bool or {metric: bool}.
    test: None, "welch" (unpaired) or "wilcoxon" (paired by seed). With a test, every method whose result is
          not significantly different from the best at level alpha is also bold (marked tie).
    """
    rows = list(rows)
    metrics = list(metrics)
    methods = list(methods) if methods is not None else sorted(df[method].unique())
    lib = lower_is_better if isinstance(lower_is_better, dict) else {m: lower_is_better for m in metrics}
    # Labels I pass are LaTeX already (e.g. "Rel. $L^2$") and are used verbatim; labels made from column names are escaped.
    mlab = {m: _latex_escape(m.upper()) for m in metrics}
    mlab.update(metric_labels or {})
    rlab = {r: _latex_escape(r.capitalize()) for r in rows}
    rlab.update(row_labels or {})

    g = df.groupby(rows + [method])
    stats_ = g[metrics].agg(["mean", "std", "count"])
    seeds_seen = sorted({int(c) for c in df.groupby(rows + [method])[seed].nunique().unique()})

    ncol = len(methods) * len(metrics)
    spec = "l" * len(rows) + "c" * ncol
    lines = [r"\begin{tabular}{" + spec + "}", r"\toprule"]
    head1 = " & ".join([""] * len(rows))
    if len(metrics) > 1:
        head1 += " & " + " & ".join(rf"\multicolumn{{{len(metrics)}}}{{c}}{{{_latex_escape(m)}}}" for m in methods)
        lines.append(head1 + r" \\")
        cm, start = [], len(rows) + 1
        for _ in methods:
            cm.append(rf"\cmidrule(lr){{{start}-{start + len(metrics) - 1}}}")
            start += len(metrics)
        lines.append(" ".join(cm))
        head2 = " & ".join(rlab[r] for r in rows) + " & " + " & ".join(
            mlab[m] + (r"$\downarrow$" if lib[m] else r"$\uparrow$") for _ in methods for m in metrics)
        lines.append(head2 + r" \\")
    else:
        lines.append(" & ".join(rlab[r] for r in rows) + " & " +
                     " & ".join(_latex_escape(m) for m in methods) + r" \\")
    lines.append(r"\midrule")

    keys = sorted({k[:-1] if isinstance(k, tuple) else (k,) for k in stats_.index}, key=lambda t: tuple(str(x) for x in t))
    # keep the data's own order of row keys
    order = df[rows].drop_duplicates().apply(tuple, axis=1).tolist()
    keys = [k for k in order if k in set(keys)]

    wins = {m: {meth: 0 for meth in methods} for m in metrics}
    single_seed = False
    prev_block = None
    for k in keys:
        if prev_block is not None and k[0] != prev_block:
            lines.append(r"\midrule")
        cell = {}                                   # (method, metric) -> LaTeX string
        for m in metrics:
            means = {}
            for meth in methods:
                idx = k + (meth,)
                if idx in stats_.index:
                    means[meth] = stats_.loc[idx, (m, "mean")]
            ranked = sorted(means, key=lambda x: means[x], reverse=not lib[m])
            best = ranked[0] if ranked else None
            second = ranked[1] if len(ranked) > 1 else None
            if best is not None:
                wins[m][best] += 1
            ties = set()
            if test and best is not None:
                bvals = df.loc[(df[rows].apply(tuple, axis=1) == k) & (df[method] == best), m].to_numpy()
                for meth in means:
                    if meth == best:
                        continue
                    vals = df.loc[(df[rows].apply(tuple, axis=1) == k) & (df[method] == meth), m].to_numpy()
                    p = _pvalue(bvals, vals, test)
                    if p is not None and p >= alpha:
                        ties.add(meth)
            for meth in methods:
                idx = k + (meth,)
                if idx not in stats_.index:
                    cell[(meth, m)] = "--"
                    continue
                mu, sd, n = stats_.loc[idx, (m, "mean")], stats_.loc[idx, (m, "std")], int(stats_.loc[idx, (m, "count")])
                s = f"{mu:.{decimals}f}"
                if show_std and n >= 2 and not math.isnan(sd):
                    s += rf"{{\scriptsize$\pm${sd:.{decimals}f}}}"
                if bold_best and (meth == best or meth in ties):
                    s = r"\textbf{" + s + "}"
                elif underline_second and meth == second:
                    s = r"\underline{" + s + "}"
                if n < 2:                           # prototype cell: one seed, never a reported result
                    s += r"$^\dagger$"
                    single_seed = True
                cell[(meth, m)] = s
        cells = [cell[(meth, m)] for meth in methods for m in metrics]   # same order as the header
        shown = [(_latex_escape(k[0]) if k[0] != prev_block else "")] + [_latex_escape(x) for x in k[1:]]
        lines.append(" & ".join(shown + cells) + r" \\")
        prev_block = k[0]
    lines += [r"\bottomrule", r"\end{tabular}"]

    return {
        "latex": "\n".join(lines) + "\n",
        "seeds": seeds_seen,
        "test": test, "alpha": alpha if test else None,
        "wins": wins,
        "single_seed_cells": single_seed,
        "caption_hint": (
            f"Mean $\\pm$ sd over {max(seeds_seen)} seeds. "
            "Best in bold, second best underlined"
            + (f"; methods not significantly different from the best ({test} test, $p\\ge{alpha}$) are also bold." if test else ".")
            + (" $^\\dagger$single seed: PROTOTYPE, not for the paper." if single_seed else "")
        ),
    }


def _git_commit(path: Path):
    try:
        out = subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


def save_table(tab: dict, stem, sources=(), tag="reportable"):
    """Write <stem>_tabular.tex and <stem>_sources.json; returns the paths."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    tex = stem.parent / (stem.name + "_tabular.tex")
    tex.write_text(f"% generated by tables.py on {_dt.date.today()}; do not edit by hand\n" + tab["latex"], encoding="utf-8")
    meta = {
        "table": stem.name, "drawn": _dt.datetime.now().isoformat(timespec="seconds"), "tag": tag,
        "sources": [str(Path(s)) for s in sources], "seeds": tab["seeds"], "test": tab["test"],
        "alpha": tab["alpha"], "wins": tab["wins"], "git_commit": _git_commit(stem.parent),
    }
    js = stem.parent / (stem.name + "_sources.json")
    js.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return [tex, js]
