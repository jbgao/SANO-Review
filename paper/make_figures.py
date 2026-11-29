r"""Figures of the paper.

    python make_figures.py [fig1_motivation e4_data_curve]

fig1_motivation  Figure 1. Illustrative toy model, no experiment data: one smooth bump z at an input-dependent place,
                 u_s = z o Psi_s with a certified warp; (a) the family, (b) its sine coefficients against the position of
                 the feature, (c) the family in aligned coordinates.
e4_data_curve    Figure 2. Reads the per-seed results of E4_high_contrast_darcy/results.

"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle as S  # noqa: E402

VENUE = "jmlr"


# --------------------------------------------------------------------------------------------- motivation figure
# Toy model (illustrative, no experiment data): d = 1. Every solution is one smooth profile z at an input-dependent place,
# u_s = z o Psi_s with Psi_s(x) = x + s chi(x), chi a smooth cutoff equal to 1 on [0.25, 0.75] (so the warp is certified with
# kappa = max |s chi'| < 1, printed below), z(y) = bump of half-width EPS centred at 1/2. u_s is then the bump centred at 1/2 - s.
EPS = 0.07
RAMP = 0.25


def _bump(u):
    out = np.zeros_like(u)
    m = np.abs(u) < 1
    out[m] = np.e * np.exp(-1.0 / (1.0 - u[m] ** 2))       # peak value 1
    return out


def _chi(x):
    t = np.clip(np.minimum(x / RAMP, (1.0 - x) / RAMP), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)                           # smoothstep; |chi'| <= 1.5 / RAMP


def _psi(x, s):
    return x + s * _chi(x)


def _u(x, s):
    return _bump((_psi(x, s) - 0.5) / EPS)


def _support(u, floor=1e-9):
    """Mask the exactly-zero part of a compactly supported curve so that only the feature is drawn in colour."""
    return np.where(u > floor, u, np.nan)


def fig1_motivation():
    S.apply_style(VENUE)
    N = 2 ** 14
    h = 1.0 / N
    x = (np.arange(N) + 0.5) * h
    shifts = [0.15, 0.0, -0.15]                              # feature centres 0.35, 0.50, 0.65
    names = [r"$a_1$", r"$a_2$", r"$a_3$"]
    cols = [S.PALETTE["proposed"], S.PALETTE["variant"], S.PALETTE["accent"]]
    lss = ["-", "-", "-"]                                    # same shape in all three: identity is carried by colour, label and marker
    mks = ["o", "s", "^"]
    kappa = max(abs(s) * 1.5 / RAMP for s in shifts)
    print(f"motivation: certified warp, kappa = max|s chi'| <= {kappa:.2f} (< 1)")

    fig = plt.figure(figsize=S.size(VENUE, "double", 0.38))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.15, 1], wspace=0.82)
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, i]) for i in range(3))
    ax_cb = ax_b.inset_axes([1.03, 0.0, 0.045, 1.0])          # colour bar tied to the heat map

    # (a) the family: one profile at input-dependent places
    ax_a.axhline(0, color="#BBBBBB", lw=0.8)
    for s, lab, c, ls in zip(shifts, names, cols, lss):
        ax_a.plot(x, _support(_u(x, s)), color=c, ls=ls, lw=1.5)
        ax_a.text(0.5 - s, 1.06, lab, color=c, ha="center", va="bottom", fontsize=7)
    ax_a.set_xlim(0, 1)
    ax_a.set_ylim(-0.08, 1.3)
    ax_a.set_xlabel("position $x$")
    ax_a.set_ylabel(r"solution $u_a(x)$")
    S.panel_label(ax_a, "(a)")

    # (b) fixed sine dictionary: coefficients as a function of where the feature sits
    J = 64
    cs = np.linspace(0.32, 0.68, 241)                         # feature centre = 1/2 - s
    B = np.sqrt(2.0) * np.sin(np.pi * np.outer(x, np.arange(1, J + 1)))    # N x J
    C = np.stack([h * (_u(x, 0.5 - c) @ B) for c in cs], axis=1)           # J x len(cs)
    c_ref = h * (_u(x, 0.0) @ B)
    energy = np.cumsum(c_ref ** 2) / np.sum(c_ref ** 2)
    j99 = int(np.argmax(energy >= 0.99) + 1)
    print(f"motivation(b): modes holding 99% of the energy of one profile: {j99} (of {J} shown)")
    im = ax_b.imshow(C / np.abs(C).max(), origin="lower", aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1,
                     extent=[cs[0], cs[-1], 0.5, J + 0.5], interpolation="nearest")
    ax_b.axhline(j99, color="#222222", lw=0.8, ls=":")
    ax_b.text(cs[-1] - 0.01, j99 + 1.5, f"99% of one profile's\nenergy: $j \\leq {j99}$", ha="right", va="bottom",
              fontsize=6, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.0))
    ax_b.set_xlim(cs[0], cs[-1])
    ax_b.set_xlabel("position of the feature")
    ax_b.set_ylabel("sine mode $j$")
    for s, c, mk in zip(shifts, cols, mks):                  # mark the three inputs of panel (a)
        ax_b.plot([0.5 - s], [1.0], marker=mk, color="white", mec=c, mew=1.1, ms=4.2, clip_on=False, ls="none")
    cb = fig.colorbar(im, cax=ax_cb)
    cb.ax.set_title("scaled\ncoeff.", fontsize=6, pad=3)
    cb.set_ticks([-1, 0, 1])
    cb.ax.tick_params(labelsize=6)
    S.panel_label(ax_b, "(b)")

    # (c) aligned coordinates: the whole family collapses onto one profile, a single mode
    y = np.linspace(0, 1, 4001)
    ax_c.axhline(0, color="#BBBBBB", lw=0.8)
    for k, (s, lab, c, ls, mk) in enumerate(zip(shifts, names, cols, lss, mks)):
        xs = np.interp(y, _psi(x, s), x)                      # Psi_s is increasing, so this is Psi_s^{-1}(y)
        v = _support(_u(xs, s))
        ax_c.plot(y, v, color=c, ls=ls, lw=1.4, marker=mk, markevery=(40 + 33 * k, 100), ms=3.0, label=lab)
    ax_c.set_xlim(0.2, 0.8)                                  # zoom on the feature; the profile is zero elsewhere
    ax_c.set_ylim(-0.08, 1.3)
    ax_c.set_xlabel(r"aligned coordinate $y$")
    ax_c.set_ylabel(r"$u_a\circ\Psi_{\eta(a)}^{-1}$")
    ax_c.text(0.215, 1.27, "one profile,\none mode", ha="left", va="top", fontsize=6.5)
    ax_c.legend(loc="upper right", fontsize=6.5, ncol=1, handlelength=1.8, frameon=False, bbox_to_anchor=(1.02, 1.02))
    S.panel_label(ax_c, "(c)")

    S.finalize(fig, HERE / "fig1_motivation", sources=["toy model in make_figures.py (illustrative; no experiment data)"],
               tag="illustrative")


# --------------------------------------------------------------------------------------------- E4 data curve
E4 = HERE.parent / "E4_high_contrast_darcy" / "results"
E4_MODELS = [("fno_bc", "fno_bc"), ("sano_f8_no_warp", "SANO w/o warp"), ("sano_f8", "SANO")]
E4_NS = [128, 512, 1024]
E4_LR = 0.001                     # pre-registered default learning rate, used for every n in this figure
E4_SEEDS = [0, 1, 2, 3, 4]


def _e4_load():
    import json
    err, files = {}, []
    for key, _ in E4_MODELS:
        for n in E4_NS:
            for s in E4_SEEDS:
                f = E4 / f"{key}_n{n}_lr{E4_LR}_seed{s}.json"
                err[(key, n, s)] = json.loads(f.read_text(encoding="utf-8"))["test_rel_l2_mean"]
                files.append(f)
    return err, files


def e4_data_curve():
    S.apply_style(VENUE)
    err, files = _e4_load()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=S.size(VENUE, "double", 0.36), gridspec_kw={"wspace": 0.34})
    ns = np.array(E4_NS, float)

    # (a) test error vs n
    for key, lab in E4_MODELS:
        M = np.array([[err[(key, n, s)] for s in E4_SEEDS] for n in E4_NS])
        S.band_line(ax_a, ns, M.mean(1), M.std(1, ddof=1), lab, len(E4_SEEDS))
    ax_a.set_xscale("log", base=2)
    ax_a.set_yscale("log")
    ax_a.set_xticks(ns, [str(n) for n in E4_NS])
    ax_a.set_xlabel("training samples $n$")
    ax_a.set_ylabel("test relative $L^2$ error\n(lower is better)")
    ax_a.legend(loc="lower left", fontsize=6.5)
    S.panel_label(ax_a, "(a)")

    # (b) paired relative difference to fno_bc, per seed
    ax_b.axhline(0, color="#999999", lw=0.7)
    offs = {"SANO w/o warp": -0.06, "SANO": 0.06}
    for key, lab in E4_MODELS[1:]:
        col, ls, mk = S.style_for(lab)
        D = np.array([[100 * (err[("fno_bc", n, s)] - err[(key, n, s)]) / err[("fno_bc", n, s)] for s in E4_SEEDS]
                      for n in E4_NS])
        xs = ns * 2 ** offs[lab]
        for i in range(len(E4_NS)):
            ax_b.plot(np.full(len(E4_SEEDS), xs[i]), D[i], ls="none", marker=mk, color=col, alpha=0.45, ms=2.6)
        A = np.array([[err[("fno_bc", n, s)] for s in E4_SEEDS] for n in E4_NS]).mean(1)
        B = np.array([[err[(key, n, s)] for s in E4_SEEDS] for n in E4_NS]).mean(1)
        R = 100 * (A - B) / A                      # ratio of means, as in the pre-registered verdicts
        ax_b.plot(xs, R, color=col, ls=ls, marker=mk, lw=1.7 if S.is_proposed(lab) else 1.2,
                  label=f"{lab}", zorder=3)
        print(f"e4 {lab}: improvement over fno_bc, ratio of means (%) at n={E4_NS}:", np.round(R, 2))
    ax_b.set_xscale("log", base=2)
    ax_b.set_xticks(ns, [str(n) for n in E4_NS])
    ax_b.set_xlabel("training samples $n$")
    ax_b.set_ylabel("improvement over fno_bc (%)\n(higher is better)")
    ax_b.legend(loc="lower left", fontsize=6.5, title="line: ratio of means; dots: seeds", title_fontsize=6)
    S.panel_label(ax_b, "(b)")
    S.seed_note(fig, len(E4_SEEDS))

    S.finalize(fig, HERE / "e4_data_curve", sources=[str(f.relative_to(HERE.parent)) for f in files], tag="reportable")


FIGS = {"fig1_motivation": fig1_motivation, "e4_data_curve": e4_data_curve}

if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGS)
    for n in names:
        FIGS[n]()
        print("wrote", n, flush=True)
