"""E5 (sano_project): train one job, or list / run all jobs.

  python -u e5_run.py --model sano_r1 --r 0 --eps 0.01 --seed 0
  python e5_run.py --list-jobs        # one line per job: name model r eps seed
  python -u e5_run.py --all           # every job in sequence (used by smoke.sh)
  python -u e5_run.py --data-only     # build the data cache
Finished jobs (results/<name>.json present) are skipped, so a rerun after a disconnect resumes.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch

from common import (SMOKE, job_name, list_jobs, load_config, load_data, results_dir, status)
from e5_models import build


def rel_l2(pred, true):
    return torch.linalg.norm(pred - true, dim=1) / torch.linalg.norm(true, dim=1)


def run_job(cfg, model, r, eps, seed):
    rd = results_dir(cfg)
    name = job_name(model, r, eps, seed)
    out = rd / f"{name}.json"
    if out.exists():
        print(f"[skip] {name}", flush=True)
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)
    data = load_data(cfg, eps)
    a_tr = torch.tensor(data["a_train"], device=device)
    u_tr = torch.tensor(data["u_train"], device=device)
    a_te = torch.tensor(data["a_test"], device=device)
    u_te = torch.tensor(data["u_test"], device=device)
    net = build(model, r, cfg, data, device).to(device)
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    tc = cfg["training"]
    opt = torch.optim.Adam(net.parameters(), lr=tc["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["epochs"])
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = a_tr.shape[0]
    t0 = time.time()
    print(f"[start] {name} device={device} params={n_params}", flush=True)
    for ep in range(tc["epochs"]):
        perm = torch.randperm(n, generator=g).to(device)
        tot = 0.0
        for i in range(0, n, tc["batch"]):
            idx = perm[i:i + tc["batch"]]
            loss = rel_l2(net(a_tr[idx]), u_tr[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        status(f"{name} epoch {ep + 1}/{tc['epochs']} train {tot / n:.4f}")
        if (ep + 1) % max(1, tc["epochs"] // 15) == 0 or ep == 0:
            print(f"[epoch {ep + 1:5d}] train rel L2 {tot / n:.5f}  ({time.time() - t0:.0f}s)", flush=True)
    net.eval()
    with torch.no_grad():
        if model == "sano_r1":
            pred, eta = net(a_te, return_eta=True)
            s = torch.tensor(data["s_test"], device=device)
            eta_corr = float(np.corrcoef(eta.cpu().numpy(), s.cpu().numpy())[0, 1]) if len(s) > 2 else math.nan
            extra = {"eta_test_min": float(eta.min()), "eta_test_max": float(eta.max()), "eta_s_corr": eta_corr,
                     "eta_s_mean_abs_diff": float((eta - s).abs().mean())}
        else:
            pred = net(a_te)
            extra = {}
        e = rel_l2(pred, u_te).cpu().numpy()
    res = {"model": model, "r": r, "eps": eps, "seed": seed, "n_params": n_params, "device": device, "smoke": SMOKE,
           "epochs": tc["epochs"], "train_seconds": time.time() - t0,
           "test_rel_l2_mean": float(e.mean()), "test_rel_l2_median": float(np.median(e)), "test_rel_l2_max": float(e.max()),
           "test_rel_l2_per_sample": e.tolist(), **extra}
    out.write_text(json.dumps(res, indent=1))
    print(f"[done] {name} test rel L2 {e.mean():.5f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--r", type=int, default=0)
    ap.add_argument("--eps", type=float)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--list-jobs", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--data-only", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    if args.data_only:
        for eps in cfg["data"]["eps_list"]:
            load_data(cfg, eps)
            print(f"[data] eps={eps} ready", flush=True)
        return
    if args.list_jobs:
        for m, r, eps, s in list_jobs(cfg):
            print(job_name(m, r, eps, s), m, r, eps, s)
        return
    if args.all:
        for m, r, eps, s in list_jobs(cfg):
            run_job(cfg, m, r, eps, s)
        return
    run_job(cfg, args.model, args.r, args.eps, args.seed)


if __name__ == "__main__":
    main()
