"""E5b (sano_project): train one (model, eps, seed, restart) job, or list / run all jobs.

  python -u e5b_run.py --model sano_r1 --r 0 --eps 0.01 --seed 0 --restart 3
  python e5b_run.py --list-jobs        # one line per job: name model r eps seed restart
  python -u e5b_run.py --all           # every job in sequence (used by smoke.sh)
  python -u e5b_run.py --data-only     # build the data cache
Finished jobs (results/<name>.json present) are skipped, so a rerun after a disconnect resumes.
Each result stores the final TRAINING loss (full training set, eval mode), which summarize.py uses to select the restart.
"""
from __future__ import annotations

import common  # noqa: F401  (caps BLAS threads before numpy/torch are imported)

import argparse
import json
import math
import time

import numpy as np
import torch

from common import SMOKE, job_name, list_jobs, load_config, load_data, results_dir, status, torch_seed
from e5_models import build


def rel_l2(pred, true):
    return torch.linalg.norm(pred - true, dim=1) / torch.linalg.norm(true, dim=1)


def run_job(cfg, model, r, eps, seed, restart):
    rd = results_dir(cfg)
    name = job_name(model, r, eps, seed, restart)
    out = rd / f"{name}.json"
    if out.exists():
        print(f"[skip] {name}", flush=True)
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ts = torch_seed(seed, restart)
    torch.manual_seed(ts)
    np.random.seed(ts)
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
    g = torch.Generator(device="cpu").manual_seed(ts)
    n = a_tr.shape[0]
    t0 = time.time()
    print(f"[start] {name} device={device} params={n_params} torch_seed={ts}", flush=True)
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
        train_final = float(rel_l2(net(a_tr), u_tr).mean())          # selection criterion (training data only)
        if model == "sano_r1":
            pred, eta = net(a_te, return_eta=True)
            s = data["s_test"]
            e_np = eta.cpu().numpy()
            corr = float(np.corrcoef(e_np, s)[0, 1]) if len(s) > 2 and e_np.std() > 0 else math.nan
            extra = {"eta_test_min": float(e_np.min()), "eta_test_max": float(e_np.max()), "eta_s_corr": corr,
                     "eta_s_mean_abs_diff": float(np.abs(e_np - s).mean())}
        else:
            pred = net(a_te)
            extra = {}
        e = rel_l2(pred, u_te).cpu().numpy()
    res = {"model": model, "r": r, "eps": eps, "seed": seed, "restart": restart, "torch_seed": ts, "n_params": n_params,
           "device": device, "smoke": SMOKE, "epochs": tc["epochs"], "train_seconds": time.time() - t0,
           "train_rel_l2_final": train_final,
           "test_rel_l2_mean": float(e.mean()), "test_rel_l2_median": float(np.median(e)), "test_rel_l2_max": float(e.max()),
           "test_rel_l2_per_sample": e.tolist(), **extra}
    out.write_text(json.dumps(res, indent=1))
    print(f"[done] {name} final train rel L2 {train_final:.5f}  test rel L2 {e.mean():.5f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--r", type=int, default=0)
    ap.add_argument("--eps", type=float)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--restart", type=int, default=0)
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
        for m, r, eps, s, k in list_jobs(cfg):
            print(job_name(m, r, eps, s, k), m, r, eps, s, k)
        return
    if args.all:
        for m, r, eps, s, k in list_jobs(cfg):
            run_job(cfg, m, r, eps, s, k)
        return
    run_job(cfg, args.model, args.r, args.eps, args.seed, args.restart)


if __name__ == "__main__":
    main()
