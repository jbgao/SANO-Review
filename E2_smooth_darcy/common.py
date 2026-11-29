"""Shared code for E1 (sano_project): config loading, smoke mode, heartbeat, data cache.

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
        cfg["results_dir"] = cfg["results_dir_smoke"]
    return cfg


def results_dir(cfg):
    d = HERE / cfg["results_dir"]
    d.mkdir(exist_ok=True)
    (d / "logs").mkdir(exist_ok=True)
    return d


# ---- data -----------------------------------------------------------------------------------
def get_data(cfg):
    """Generate (once) and cache the train/val/test Darcy splits with fixed data seeds."""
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
            t = time.time()
            ds = make_dataset("darcy", d["n"], d[f"n_{split}"], d[f"data_seed_{split}"],
                              roughness=d["roughness"], contrast=d["contrast"])
            x, y = ds.tensors
            tmp = f.with_name(f.stem + ".tmp.npz")
            np.savez(tmp, x=x.numpy(), y=y.numpy())
            os.replace(tmp, f)
            print(f"[data] {f.name} done in {time.time() - t:.1f}s", flush=True)
        z = np.load(f)
        out[split] = (z["x"], z["y"])
    return out
