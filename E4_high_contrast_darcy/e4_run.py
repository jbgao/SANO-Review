"""E4: train one (model, n_train, lr, seed) job on cached high-contrast Darcy and record test error
(+ warp diagnostics for sano_f8). Training loop identical to E2 (e1d_run.py).

    python -u e4_run.py --model sano_f8_no_warp --ntrain 512 --lr 0.001 --seed 0
    python -u e4_run.py --list-jobs      # one line per job in config.json (used by run_all.sh)
    python -u e4_run.py --all            # every job, sequentially
    python -u e4_run.py --data-only      # just build / check the data cache

Writes results/<model>_n<n_train>_lr<lr>_seed<seed>.json atomically; finished jobs are skipped on restart.
"""
from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
import torch

from common import SMOKE, get_data, load_config, results_dir, status

from e1d_models import F8AdaptiveLayer as AdaptiveIntegralLayer, build_f8 as build  # noqa: E402


def job_name(model, ntrain, lr, seed):
    return f"{model}_n{ntrain}_lr{lr:g}_seed{seed}"


def all_jobs(cfg):
    jobs = []
    for arm in cfg["arms"]:
        for s in cfg["training"]["seeds"]:
            for lr in arm["lrs"]:
                for m in arm["models"]:
                    jobs.append((m, arm["n_train"], lr, s))
    return jobs


def rel_l2(pred, y):
    return torch.linalg.vector_norm((pred - y).flatten(1), dim=1) / (torch.linalg.vector_norm(y.flatten(1), dim=1) + 1e-8)


@torch.no_grad()
def evaluate(model, x, y, dev, batch=64):
    model.eval()
    errs = []
    for i in range(0, len(x), batch):
        errs.append(rel_l2(model(x[i:i + batch].to(dev)), y[i:i + batch].to(dev)).cpu())
    return torch.cat(errs).numpy()


@torch.no_grad()
def warp_diagnostics(model, x, dev):
    blocks = [m for m in model.modules() if isinstance(m, AdaptiveIntegralLayer)]
    a = x.to(dev)
    model.eval()
    etas = [[] for _ in blocks]
    fields = [[] for _ in blocks]
    for i in range(0, len(a), 64):
        model(a[i:i + 64])
        for li, blk in enumerate(blocks):
            etas[li].append(blk.last_eta)
            fields[li].append(blk.last_warp)
    out = {"layers": []}
    for li, blk in enumerate(blocks):
        eta = torch.cat(etas[li]); d = torch.cat(fields[li])
        dstd = d.std(0); dmax = d.flatten(1).abs().max(1).values
        out["layers"].append({
            "layer": li,
            "disp_std_over_inputs_max_over_points": [float(dstd[0].max()), float(dstd[1].max())],
            "max_abs_disp_mean_over_inputs": float(dmax.mean()),
            "certificate_sum_abs_eta_L_max": float((eta.abs() * blk.L).sum(-1).max()),
        })
    out["max_disp_std"] = max(max(l["disp_std_over_inputs_max_over_points"]) for l in out["layers"]) if blocks else 0.0
    return out


def run_one(cfg, data, model_name, ntrain, lr, seed, dev, rdir):
    name = job_name(model_name, ntrain, lr, seed)
    f = rdir / f"{name}.json"
    if f.exists():
        print(f"[skip] {f.name} exists", flush=True)
        return
    tr, mc = cfg["training"], cfg["models"]
    if ntrain > len(data["train"][0]):
        raise ValueError(f"n_train {ntrain} > cached train size {len(data['train'][0])}")
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    xtr, ytr = (torch.from_numpy(v[:ntrain]) for v in data["train"])      # nested arms: first n samples
    xva, yva = (torch.from_numpy(v) for v in data["val"])
    xte, yte = (torch.from_numpy(v) for v in data["test"])
    model = build(model_name, mc).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=tr["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tr["epochs"])
    g = torch.Generator().manual_seed(seed)
    history = []
    t0 = time.time()
    print(f"[start] {name}: {n_params} params, {ntrain} train samples, device {dev}", flush=True)
    for ep in range(tr["epochs"]):
        status(f"{name} epoch {ep + 1}/{tr['epochs']}")
        model.train()
        perm = torch.randperm(len(xtr), generator=g)
        tot, cnt = 0.0, 0
        for i in range(0, len(xtr), tr["batch"]):
            idx = perm[i:i + tr["batch"]]
            xb, yb = xtr[idx].to(dev), ytr[idx].to(dev)
            opt.zero_grad()
            loss = rel_l2(model(xb), yb).mean()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx); cnt += len(idx)
        sched.step()
        val = float(evaluate(model, xva, yva, dev).mean())
        rec = {"epoch": ep + 1, "train_rel_l2": tot / cnt, "val_rel_l2": val, "elapsed_s": time.time() - t0}
        history.append(rec)
        if (ep + 1) % tr["log_every_epochs"] == 0 or ep + 1 == tr["epochs"]:
            print(json.dumps({"job": name, **rec}), flush=True)
    train_time = time.time() - t0

    status(f"{name}: test evaluation")
    test = evaluate(model, xte, yte, dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.time(); evaluate(model, xte, yte, dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    infer_ms_per_sample = 1000 * (time.time() - t1) / len(xte)

    res = {"model": model_name, "n_train": ntrain, "lr": lr, "seed": seed, "n_params": n_params,
           "device": str(dev), "smoke": SMOKE,
           "test_rel_l2_mean": float(test.mean()), "test_rel_l2_median": float(np.median(test)),
           "test_rel_l2_max": float(test.max()), "test_rel_l2_per_sample": test.tolist(),
           "final_val_rel_l2": history[-1]["val_rel_l2"], "train_time_s": train_time,
           "infer_ms_per_sample": infer_ms_per_sample, "history": history}
    if model_name == "sano_f8":
        res["warp"] = warp_diagnostics(model, xte, dev)
        for b in [m for m in model.modules() if isinstance(m, AdaptiveIntegralLayer)]:
            b.warp = False                                   # post-hoc warp off, same trained weights
        off = evaluate(model, xte, yte, dev)
        res["posthoc_warp_off_test_rel_l2_mean"] = float(off.mean())
        res["posthoc_warp_off_rel_change"] = float(abs(off.mean() - test.mean()) / test.mean())
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(f)
    print(f"[done] {f.name}: test rel L2 {res['test_rel_l2_mean']:.4e} ({train_time:.0f}s)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    p.add_argument("--ntrain", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--all", action="store_true")
    p.add_argument("--list-jobs", action="store_true")
    p.add_argument("--data-only", action="store_true")
    args = p.parse_args()
    cfg = load_config()
    if args.list_jobs:
        for m, n, lr, s in all_jobs(cfg):
            print(f"{job_name(m, n, lr, s)} {m} {n} {lr:g} {s}")
        return
    rdir = results_dir(cfg)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    status("loading data")
    data = get_data(cfg)
    if args.data_only:
        print(f"[data] train {data['train'][0].shape}, val {data['val'][0].shape}, test {data['test'][0].shape}", flush=True)
        return
    jobs = all_jobs(cfg) if args.all else [(args.model, args.ntrain, args.lr, args.seed)]
    for m, n, lr, s in jobs:
        run_one(cfg, data, m, n, lr, s, dev, rdir)
    status("finished")


if __name__ == "__main__":
    main()
