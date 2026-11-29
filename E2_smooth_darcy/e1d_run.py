"""E1d: train one (model, seed) pair on the cached Darcy splits and record error + warp diagnostics.
Same as E1b's e1b_run.py except: models from e1d_models.build_f8 (certified p = 8 warp family), and the
warp-variation statistic is the std over inputs of the displacement field, max over grid points, coordinates and layers.

    python -u e1d_run.py --model sano_f8 --seed 0
    python -u e1d_run.py --all            # every (model, seed) in config.json, sequentially
    python -u e1d_run.py --data-only      # just build the data cache

Writes results/<model>_seed<seed>.json; finished pairs are skipped on restart.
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
def warp_diagnostics(model, x, dev, warp_scale=None):
    """Per-layer statistics of the predicted F8 warp over the test inputs (sano_f8 only)."""
    blocks = [m for m in model.modules() if isinstance(m, AdaptiveIntegralLayer)]
    a = x.to(dev)
    out = {"encoder_input_mean_a": {"mean": float(a.mean(dim=(1, 2, 3)).mean()),
                                    "std_over_inputs": float(a.mean(dim=(1, 2, 3)).std())},
           "layers": []}
    model.eval()
    etas = [[] for _ in blocks]
    fields = [[] for _ in blocks]
    for i in range(0, len(a), 64):
        model(a[i:i + 64])
        for li, blk in enumerate(blocks):
            etas[li].append(blk.last_eta)                    # eta actually used in the forward pass
            fields[li].append(blk.last_warp)                 # displacement field [B, 2, H, W]
    for li, blk in enumerate(blocks):
        eta = torch.cat(etas[li])                            # [B, 8]
        d = torch.cat(fields[li])                            # [B, 2, H, W]
        dstd = d.std(0)                                      # std over inputs at each grid point
        dmax = d.flatten(1).abs().max(1).values              # per-input max |displacement|
        out["layers"].append({
            "layer": li,
            "eta_mean": eta.mean(0).cpu().tolist(),
            "eta_std_over_inputs": eta.std(0).cpu().tolist(),
            "disp_std_over_inputs_max_over_points": [float(dstd[0].max()), float(dstd[1].max())],
            "max_abs_disp_mean_over_inputs": float(dmax.mean()),
            "max_abs_disp_max_over_inputs": float(dmax.max()),
            "certificate_sum_abs_eta_L_max": float((eta.abs() * blk.L).sum(-1).max()),
        })
    # same key as E1/E1b so summarize.py applies the W1 rule unchanged (here: max over grid points, not only the centre)
    out["max_centre_disp_std"] = max(max(l["disp_std_over_inputs_max_over_points"]) for l in out["layers"]) if blocks else 0.0
    return out


def run_one(cfg, data, model_name, seed, dev, rdir):
    f = rdir / f"{model_name}_seed{seed}.json"
    if f.exists():
        print(f"[skip] {f.name} exists", flush=True)
        return
    tr, mc = cfg["training"], cfg["models"]
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    xtr, ytr = (torch.from_numpy(v) for v in data["train"])
    xva, yva = (torch.from_numpy(v) for v in data["val"])
    xte, yte = (torch.from_numpy(v) for v in data["test"])
    model = build(model_name, mc).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tr["epochs"])
    g = torch.Generator().manual_seed(seed)
    history = []
    t0 = time.time()
    print(f"[start] {model_name} seed {seed}: {n_params} params, device {dev}", flush=True)
    for ep in range(tr["epochs"]):
        status(f"{model_name} seed {seed} epoch {ep + 1}/{tr['epochs']}")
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
            print(json.dumps({"model": model_name, "seed": seed, **rec}), flush=True)
    train_time = time.time() - t0

    status(f"{model_name} seed {seed}: test evaluation")
    test = evaluate(model, xte, yte, dev)
    torch.cuda.synchronize() if dev.type == "cuda" else None
    t1 = time.time(); evaluate(model, xte, yte, dev)
    torch.cuda.synchronize() if dev.type == "cuda" else None
    infer_ms_per_sample = 1000 * (time.time() - t1) / len(xte)

    res = {"model": model_name, "seed": seed, "n_params": n_params, "device": str(dev), "smoke": SMOKE,
           "test_rel_l2_mean": float(test.mean()), "test_rel_l2_median": float(np.median(test)),
           "test_rel_l2_max": float(test.max()), "test_rel_l2_per_sample": test.tolist(),
           "final_val_rel_l2": history[-1]["val_rel_l2"], "train_time_s": train_time,
           "infer_ms_per_sample": infer_ms_per_sample, "history": history}
    if model_name.startswith("sano_f8"):
        res["warp"] = warp_diagnostics(model, xte, dev, mc["warp_scale"])
        if model_name == "sano_f8":
            blocks = [m for m in model.modules() if isinstance(m, AdaptiveIntegralLayer)]
            for b in blocks:
                b.warp = False                     # post-hoc warp off, same trained weights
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
    p.add_argument("--seed", type=int)
    p.add_argument("--all", action="store_true")
    p.add_argument("--data-only", action="store_true")
    args = p.parse_args()
    cfg = load_config()
    rdir = results_dir(cfg)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    status("loading data")
    data = get_data(cfg)
    if args.data_only:
        return
    jobs = ([(m, s) for s in cfg["training"]["seeds"] for m in cfg["models"]["list"]] if args.all
            else [(args.model, args.seed)])
    for m, s in jobs:
        run_one(cfg, data, m, s, dev, rdir)
    status("finished")


if __name__ == "__main__":
    main()
