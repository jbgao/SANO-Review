"""Shared code for E5 (sano_project): config, smoke mode, heartbeat, transport-family data and cache, warp cutoff.

Self-contained (numpy + torch only).
SANO_SMOKE=1  -> tiny data, 2 epochs, results go to results_smoke/.
SANO_HEARTBEAT=<seconds> (default 60, 0 = off) -> heartbeat line period.
"""
from __future__ import annotations

import json
import multiprocessing
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SMOKE = bool(os.environ.get("SANO_SMOKE"))

# ---- heartbeat ------------------------------------------------------------------------------
_STATUS = {"msg": "starting"}
_T0 = time.time()


def status(msg):
    """Tell the heartbeat thread what the program is doing right now."""
    _STATUS["msg"] = str(msg)


def _heartbeat(period):
    while True:
        time.sleep(period)
        print(f"[heartbeat {time.strftime('%H:%M:%S')}] {Path(sys.argv[0]).name} alive, "
              f"elapsed {time.time() - _T0:.0f}s, now: {_STATUS['msg']}", flush=True)


_HB = int(os.environ.get("SANO_HEARTBEAT", "60"))
if _HB > 0 and multiprocessing.current_process().name == "MainProcess":
    threading.Thread(target=_heartbeat, args=(_HB,), daemon=True).start()


# ---- config ---------------------------------------------------------------------------------
def load_config():
    cfg = json.loads((HERE / "config.json").read_text())
    if SMOKE:
        for sec in ("data", "models", "training"):
            cfg[sec].update(cfg.get(f"{sec}_smoke", {}))
        cfg["results_dir"] = cfg["results_dir_smoke"]
    return cfg


def results_dir(cfg):
    d = HERE / cfg["results_dir"]
    (d / "logs").mkdir(parents=True, exist_ok=True)
    return d


def job_name(model, r, eps, seed):
    tag = f"{model}_r{r}" if r else model
    return f"{tag}_eps{eps}_seed{seed}"


def list_jobs(cfg):
    jobs = []
    for eps in cfg["data"]["eps_list"]:
        for seed in cfg["training"]["seeds"]:
            for m in ("pca_net", "deeponet"):
                for r in cfg["models"]["ranks"]:
                    jobs.append((m, r, eps, seed))
            for m in ("sano_r1", "fno_coord", "fno_nocoord"):
                jobs.append((m, 0, eps, seed))
    return jobs


# ---- data -----------------------------------------------------------------------------------
def grid(N):
    return (np.arange(N) + 0.5) / N


def bump(t):
    out = np.zeros_like(t)
    m = np.abs(t) < 1
    out[m] = np.exp(1.0 - 1.0 / (1.0 - t[m] ** 2))
    return out


def make_split(cfg, eps, n, seed):
    d = cfg["data"]
    x = grid(d["N"])
    rng = np.random.default_rng(seed)
    s = rng.uniform(-d["s_max"], d["s_max"], size=n)
    c = 0.5 - s
    u = bump((x[None, :] - c[:, None]) / eps)
    a = np.exp(-((x[None, :] - c[:, None]) / d["a_width"]) ** 2)
    return a.astype(np.float32), u.astype(np.float32), s.astype(np.float32)


def load_data(cfg, eps):
    """Train/test arrays for one eps, cached in data_cache/ (or data_cache_smoke/)."""
    d = cfg["data"]
    cache = HERE / ("data_cache_smoke" if SMOKE else "data_cache")
    cache.mkdir(exist_ok=True)
    f = cache / f"eps{eps}_N{d['N']}_tr{d['n_train']}_te{d['n_test']}.npz"
    if f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files}
    status(f"generating data eps={eps}")
    atr, utr, str_ = make_split(cfg, eps, d["n_train"], d["seed_train"])
    ate, ute, ste = make_split(cfg, eps, d["n_test"], d["seed_test"])
    out = dict(a_train=atr, u_train=utr, s_train=str_, a_test=ate, u_test=ute, s_test=ste, x=grid(d["N"]).astype(np.float32))
    np.savez_compressed(f, **out)
    return out


# ---- certified cutoff warp ------------------------------------------------------------------
def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return 3 * t ** 2 - 2 * t ** 3


def chi_np(x, w):
    up = smoothstep((x - w["r_lo"]) / (w["c_lo"] - w["r_lo"]))
    down = smoothstep((w["r_hi"] - x) / (w["r_hi"] - w["c_hi"]))
    return np.minimum(up, down)


def eta_max(w):
    """|eta| * max|chi'| <= kappa; max slope of the C^1 smoothstep ramp of length L is 1.5 / L."""
    slope = max(1.5 / (w["c_lo"] - w["r_lo"]), 1.5 / (w["r_hi"] - w["c_hi"]))
    return w["kappa"] / slope


def pca_floor(u_train, u_test, r):
    """Best possible mean relative error of ANY decoder whose outputs lie in mean + span(top-r train PCs).
    (Projection is the optimal coefficient choice for a fixed subspace.)"""
    mu = u_train.mean(0)
    _, _, Vt = np.linalg.svd(u_train - mu, full_matrices=False)
    V = Vt[:r].T
    res = (u_test - mu) - ((u_test - mu) @ V) @ V.T
    return float(np.mean(np.linalg.norm(res, axis=1) / np.linalg.norm(u_test, axis=1)))
