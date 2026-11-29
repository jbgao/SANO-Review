"""Shared code for E6 (sano_project): config, smoke mode, heartbeat, E2 training splits, continuum test fields.

Imports the SANO package from the parent experiments/ folder without modifying it.
SANO_SMOKE=1  -> tiny data, 1 epoch, results go to results_smoke/.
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
PKG = HERE.parent                       # Projects/sano_project/experiments (holds the sano/ package)
sys.path.insert(0, str(PKG))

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
        for sec in ("data", "training"):
            cfg[sec].update(cfg.get(f"{sec}_smoke", {}))
        cfg["results_dir"] = cfg["results_dir_smoke"]
    return cfg


def results_dir(cfg):
    d = HERE / cfg["results_dir"]
    d.mkdir(exist_ok=True)
    (d / "logs").mkdir(exist_ok=True)
    (d / "ckpt").mkdir(exist_ok=True)
    return d


# ---- training splits (the E2 splits) --------------------------------------------------------
def get_data(cfg):
    """Train/val/test Darcy splits at the training resolution, cached with fixed data seeds."""
    from sano.data import make_dataset
    d = cfg["data"]
    cache = HERE / d["cache_dir"]
    cache.mkdir(exist_ok=True)
    out = {}
    for split in ("train", "val", "test"):
        f = cache / f"darcy_n{d['n']}_{split}_seed{d[f'data_seed_{split}']}_count{d[f'n_{split}']}.npz"
        if not f.exists():
            status(f"generating {split} data ({d[f'n_{split}']} samples, n={d['n']})")
            print(f"[data] generating {f.name}", flush=True)
            ds = make_dataset("darcy", d["n"], d[f"n_{split}"], d[f"data_seed_{split}"],
                              roughness=d["roughness"], contrast=d["contrast"])
            x, y = ds.tensors
            tmp = f.with_name(f.stem + ".tmp.npz")
            np.savez(tmp, x=x.numpy(), y=y.numpy())
            os.replace(tmp, f)
        z = np.load(f)
        out[split] = (z["x"], z["y"])
    return out


# ---- continuum test fields and finite-difference truth --------------------------------------
def fine_fields(cfg):
    """[n_test, n_fine, n_fine] float32 coefficients: the same continuum fields at every resolution
    (coarser inputs are nested node subsets)."""
    from scipy.ndimage import gaussian_filter
    d, fi = cfg["data"], cfg["data"]["fine"]
    nf = fi["n_fine"]
    f = HERE / d["cache_dir"] / f"fine_fields_n{nf}_count{fi['n_test']}_seed{fi['seed']}.npy"
    if f.exists():
        return np.load(f)
    status(f"generating {fi['n_test']} fine fields at {nf}x{nf}")
    rng = np.random.default_rng(fi["seed"])
    sigma = d["roughness"] / 32 * (nf - 1)          # E2 correlation length in physical units
    contrast = d["contrast"]
    out = np.empty((fi["n_test"], nf, nf), dtype=np.float32)
    for i in range(fi["n_test"]):
        z = gaussian_filter(rng.standard_normal((nf, nf)), sigma=sigma, mode="reflect")
        z = (z - z.mean()) / (z.std() + 1e-8)
        out[i] = np.exp(np.clip(np.log(contrast) * z / 2, -np.log(contrast), np.log(contrast)))
    np.save(f, out)
    return out


def subsample(a_fine, n):
    """Nested node subset of an [.., n_fine, n_fine] array at resolution n (n-1 divides n_fine-1)."""
    nf = a_fine.shape[-1]
    assert (nf - 1) % (n - 1) == 0, (nf, n)
    s = (nf - 1) // (n - 1)
    return a_fine[..., ::s, ::s]


def truth(cfg, a_fine, n):
    """Finite-difference solutions (same solver as the training data) on the n x n node grid."""
    from sano.data import solve_darcy
    fi = cfg["data"]["fine"]
    f = HERE / cfg["data"]["cache_dir"] / f"truth_n{n}_fine{fi['n_fine']}_count{fi['n_test']}_seed{fi['seed']}.npy"
    if f.exists():
        return np.load(f)
    status(f"finite-difference truth at n={n}")
    a = subsample(a_fine, n)
    u = np.stack([solve_darcy(a[i].astype(np.float64)) for i in range(len(a))]).astype(np.float32)
    np.save(f, u)
    return u
