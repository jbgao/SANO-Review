"""Shared code for E4 (sano_project): config loading, smoke mode, heartbeat, high-contrast Darcy data cache.

Imports the SANO package from the parent experiments/ folder (keep the layout experiments/sano + this folder).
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
PKG = HERE.parent                       # repository root (holds the sano/ package)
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
        cfg["arms"] = cfg["arms_smoke"]
        cfg["criteria"].update(cfg.get("criteria_smoke", {}))
        cfg["results_dir"] = cfg["results_dir_smoke"]
    return cfg


def results_dir(cfg):
    d = HERE / cfg["results_dir"]
    d.mkdir(exist_ok=True)
    (d / "logs").mkdir(exist_ok=True)
    return d


# ---- data -----------------------------------------------------------------------------------
def piecewise_coefficient(rng, n, roughness, a_hi, a_lo):
    """High-contrast two-phase coefficient (identical to E3a/E3c): the Gaussian random field of
    sano.data.coefficient (same rng draws, same filter, standardised), thresholded at 0."""
    from scipy.ndimage import gaussian_filter
    z = gaussian_filter(rng.standard_normal((n, n)), sigma=max(0.5, n / 32 * roughness), mode="reflect")
    z = (z - z.mean()) / (z.std() + 1e-8)
    return np.where(z >= 0, a_hi, a_lo).astype(np.float32)


def make_piecewise_dataset(n, count, seed, roughness, a_hi, a_lo):
    from sano.data import solve_darcy
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for i in range(count):
        a = piecewise_coefficient(rng, n, roughness, a_hi, a_lo)
        xs.append(a[None]); ys.append(solve_darcy(a)[None])
        if (i + 1) % 128 == 0:
            print(f"[data] {i + 1}/{count} samples", flush=True)
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)


def get_data(cfg):
    """Generate (once) and cache the splits. Train is generated at its largest size; smaller training
    arms are its first n samples (the generator draws sequentially, so the arms are nested)."""
    d = cfg["data"]
    cache = HERE / d["cache_dir"]
    cache.mkdir(exist_ok=True)
    out = {}
    for split in ("train", "val", "test"):
        f = cache / (f"darcy_pw{d['a_hi']:g}-{d['a_lo']:g}_n{d['n']}_{split}"
                     f"_seed{d[f'data_seed_{split}']}_count{d[f'n_{split}']}.npz")
        if not f.exists():
            status(f"generating {split} data ({d[f'n_{split}']} samples, n={d['n']})")
            print(f"[data] generating {f.name}", flush=True)
            t = time.time()
            x, y = make_piecewise_dataset(d["n"], d[f"n_{split}"], d[f"data_seed_{split}"],
                                          d["roughness"], d["a_hi"], d["a_lo"])
            tmp = f.with_name(f.stem + ".tmp.npz")
            np.savez(tmp, x=x, y=y)
            os.replace(tmp, f)
            print(f"[data] {f.name} done in {time.time() - t:.1f}s", flush=True)
        z = np.load(f)
        out[split] = (z["x"], z["y"])
    return out
