"""Numerical check of the discrete width family of Proposition 4.8 (Main1129.tex), d = 1.

Family: z(x) = bump((x - 1/2) / eps) with the C^infinity bump of the E5 experiments,
copies w_s = z(. + s) for s in 2*eps*{-k, ..., k}, k = floor(rho / (2*eps)), so M = 2k + 1.
For rho = 0.12 and eps = 0.01 this gives M = 13 copies with disjoint supports.

Checks (i) the copies are orthogonal on the 512-point cell-centred grid (Gram matrix of the
normalised copies against the identity) and (ii) that the best rank-r linear subspace, computed
by an uncentred SVD of the normalised copies, attains the mean relative squared error 1 - r/M
that Proposition 4.8(iii) gives as a lower bound for every r-dimensional subspace.

CPU only, runs in well under a second:  python scripts/width_discrete_check.py
"""
import numpy as np

N = 512          # grid size of the E5 experiments (cell-centred grid)
RHO = 0.12       # shift range
EPS = 0.01       # half-width of the profile
RANKS = (1, 4, 8, 12)


def bump(t):
    out = np.zeros_like(t)
    m = np.abs(t) < 1
    out[m] = np.exp(1.0 - 1.0 / (1.0 - t[m] ** 2))
    return out


def main():
    x = (np.arange(N) + 0.5) / N
    k = int(np.floor(RHO / (2 * EPS)))
    shifts = 2 * EPS * np.arange(-k, k + 1)
    M = len(shifts)
    copies = np.stack([bump((x + s - 0.5) / EPS) for s in shifts])      # w_s(x) = z(x + s)
    F = copies / np.linalg.norm(copies, axis=1, keepdims=True)          # normalised copies f_s

    gram = F @ F.T
    gram_dev = np.abs(gram - np.eye(M)).max()
    print(f"M = {M} copies, grid N = {N}, eps = {EPS}, rho = {RHO}")
    print(f"max |Gram - I| = {gram_dev:.2e}")

    sv = np.linalg.svd(F, compute_uv=False)
    worst = 0.0
    for r in RANKS:
        err = 1.0 - (sv[:r] ** 2).sum() / M       # mean over copies of dist(f_s, V_r)^2, V_r optimal
        bound = 1.0 - r / M
        worst = max(worst, abs(err - bound))
        print(f"r = {r:2d}: best rank-r mean relative squared error = {err:.6f}   1 - r/M = {bound:.6f}")
    print(f"max |error - (1 - r/M)| = {worst:.2e}")
    assert gram_dev < 1e-12 and worst < 1e-12


if __name__ == "__main__":
    main()
