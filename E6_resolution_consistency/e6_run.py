"""E6: train one (model, seed) pair on the E2 split (33x33), then evaluate the trained model on the SAME
continuum test fields at resolutions 33, 65, ..., 1025 and record the discretisation-consistency statistics.

    python -u e6_run.py --model sano_f8 --seed 0
    python -u e6_run.py --all            # every (model, seed) in config.json, sequentially
    python -u e6_run.py --eval-only --model sano_f8 --seed 0     # re-evaluate from results/ckpt

Writes results/<model>_seed<seed>.json and results/ckpt/<model>_seed<seed>.pt; finished pairs are skipped.
"""
from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
import torch

from common import (SMOKE, fine_fields, get_data, load_config, results_dir, status, subsample, truth)
from e1d_models import build_f8 as build  # noqa: E402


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
def predict(model, a_np, dev):
    """Model output [N, n, n] for coefficients a_np [N, n, n]."""
    model.eval()
    n = a_np.shape[-1]
    bs = 16 if n <= 129 else (4 if n <= 257 else 1)
    outs = []
    for i in range(0, len(a_np), bs):
        x = torch.from_numpy(np.ascontiguousarray(a_np[i:i + bs]))[:, None].to(dev)
        outs.append(model(x)[:, 0].float().cpu())
    return torch.cat(outs).numpy()


def consistency(model, cfg, dev):
    """Successive-resolution differences, slopes, and error against finite-difference truth."""
    fi = cfg["data"]["fine"]
    res = fi["resolutions"]
    a_fine = fine_fields(cfg)
    outs = {}
    for n in res:
        status(f"predicting at n={n}")
        outs[n] = predict(model, subsample(a_fine, n), dev)
    pairs = []
    for k in range(len(res) - 1):
        n, m = res[k], res[k + 1]
        ref = outs[m][:, ::2, ::2]
        diff = outs[n] - ref
        dinf = np.abs(diff).reshape(len(diff), -1).max(1) / np.abs(outs[m]).reshape(len(diff), -1).max(1)
        dl2 = np.linalg.norm(diff.reshape(len(diff), -1), axis=1) / np.linalg.norm(ref.reshape(len(diff), -1), axis=1)
        pairs.append({"n": n, "n_next": m, "h": 1.0 / (n - 1), "d_inf_mean": float(dinf.mean()),
                      "d_inf_std": float(dinf.std()), "d_l2_mean": float(dl2.mean()), "d_l2_std": float(dl2.std())})
    h = np.array([p["h"] for p in pairs])
    slope_inf = float(np.polyfit(np.log(h), np.log([p["d_inf_mean"] for p in pairs]), 1)[0])
    slope_l2 = float(np.polyfit(np.log(h), np.log([p["d_l2_mean"] for p in pairs]), 1)[0])
    slope_inf_last3 = float(np.polyfit(np.log(h[-3:]), np.log([p["d_inf_mean"] for p in pairs][-3:]), 1)[0])
    tr = {}
    for n in fi["truth_resolutions"]:
        u = truth(cfg, a_fine, n)
        e = np.linalg.norm((outs[n] - u).reshape(len(u), -1), axis=1) / np.linalg.norm(u.reshape(len(u), -1), axis=1)
        tr[str(n)] = {"rel_l2_mean": float(e.mean()), "rel_l2_std": float(e.std())}
    return {"pairs": pairs, "slope_inf": slope_inf, "slope_l2": slope_l2, "slope_inf_last3": slope_inf_last3,
            "error_vs_fd_truth": tr}


def run_one(cfg, data, model_name, seed, dev, rdir, eval_only=False):
    f = rdir / f"{model_name}_seed{seed}.json"
    ck = rdir / "ckpt" / f"{model_name}_seed{seed}.pt"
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
    history, train_time = [], None
    if eval_only or ck.exists():
        model.load_state_dict(torch.load(ck, map_location=dev))
        print(f"[ckpt] loaded {ck.name}", flush=True)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tr["epochs"])
        g = torch.Generator().manual_seed(seed)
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
        torch.save(model.state_dict(), ck)

    status(f"{model_name} seed {seed}: evaluation at the training resolution")
    test33 = evaluate(model, xte, yte, dev)
    status(f"{model_name} seed {seed}: resolution consistency")
    cons = consistency(model, cfg, dev)
    res = {"model": model_name, "seed": seed, "n_params": n_params, "device": str(dev), "smoke": SMOKE,
           "test_rel_l2_mean_E2_split": float(test33.mean()), "train_time_s": train_time,
           "final_val_rel_l2": history[-1]["val_rel_l2"] if history else None, "history": history, **cons}
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(f)
    print(f"[done] {f.name}: slope_inf {cons['slope_inf']:.2f}, slope_l2 {cons['slope_l2']:.2f}, "
          f"E2-split test {res['test_rel_l2_mean_E2_split']:.4e}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    p.add_argument("--seed", type=int)
    p.add_argument("--all", action="store_true")
    p.add_argument("--data-only", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    args = p.parse_args()
    cfg = load_config()
    rdir = results_dir(cfg)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    status("loading data")
    data = get_data(cfg)
    a_fine = fine_fields(cfg)
    for n in cfg["data"]["fine"]["truth_resolutions"]:
        truth(cfg, a_fine, n)
    if args.data_only:
        return
    jobs = ([(m, s) for s in cfg["training"]["seeds"] for m in cfg["models"]["list"]] if args.all
            else [(args.model, args.seed)])
    for m, s in jobs:
        run_one(cfg, data, m, s, dev, rdir, args.eval_only)
    status("finished")


if __name__ == "__main__":
    main()
