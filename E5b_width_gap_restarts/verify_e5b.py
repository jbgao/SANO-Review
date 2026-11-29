"""Independent recomputation of E5b verdicts from raw per-job JSON files."""
import json, glob, os, sys, statistics as st
from collections import defaultdict

R = sys.argv[1]
runs = defaultdict(list)
for f in glob.glob(os.path.join(R, "*.json")):
    if os.path.basename(f).startswith("summary"):
        continue
    d = json.load(open(f))
    arm = d["model"] + (f"_r{d['r']}" if d["model"] in ("pca_net", "deeponet") else "")
    runs[(arm, d["eps"], d["seed"])].append(d)

print("cells", len(runs), "jobs", sum(len(v) for v in runs.values()))
bad = [k for k, v in runs.items() if len(v) != 5]
print("cells without 5 restarts:", bad)

sel = {}
for k, v in runs.items():
    b = min(v, key=lambda d: d["train_rel_l2_final"])
    sel[k] = b

arms = sorted({k[0] for k in runs})
for eps in (0.04, 0.02, 0.01):
    means = {a: st.mean(sel[(a, eps, s)]["test_rel_l2_mean"] for s in range(5)) for a in arms}
    lin = min((a for a in arms if a.startswith(("pca_net", "deeponet"))), key=lambda a: means[a])
    for B in ("sano_r1", "fno_coord"):
        d = [sel[(lin, eps, s)]["test_rel_l2_mean"] - sel[(B, eps, s)]["test_rel_l2_mean"] for s in range(5)]
        rel = 1 - means[B] / means[lin]
        ratio = st.mean(d) / st.stdev(d)
        print(f"eps={eps} {B} vs {lin}: A={means[lin]:.4f} B={means[B]:.4f} rel={rel:.3f} gap/sd={ratio:.1f} wins={sum(x>0 for x in d)}/5")
    # sano restarts
    rs = [d for s in range(5) for d in runs[("sano_r1", eps, s)]]
    fail = [d for d in rs if d["train_rel_l2_final"] > 0.5]
    ok = [d for d in rs if d["train_rel_l2_final"] <= 0.5]
    print(f"   sano restarts failed {len(fail)}/25; per seed:",
          [sum(d['train_rel_l2_final'] > 0.5 for d in runs[('sano_r1', eps, s)]) for s in range(5)])
    print(f"   ok: train max {max(d['train_rel_l2_final'] for d in ok):.4f} test max {max(d['test_rel_l2_mean'] for d in ok):.4f};"
          f" fail: train min {min(d['train_rel_l2_final'] for d in fail):.4f} test min {min(d['test_rel_l2_mean'] for d in fail):.4f}")
    print("   selected sano test:", [round(sel[('sano_r1', eps, s)]['test_rel_l2_mean'], 4) for s in range(5)],
          "train:", [round(sel[('sano_r1', eps, s)]['train_rel_l2_final'], 4) for s in range(5)])
    # other arms failure check
    for a in arms:
        if a == "sano_r1":
            continue
        tr = [d["train_rel_l2_final"] for s in range(5) for d in runs[(a, eps, s)]]
        te = [d["test_rel_l2_mean"] for s in range(5) for d in runs[(a, eps, s)]]
        print(f"   {a}: restart test range {min(te):.4f}-{max(te):.4f}, train range {min(tr):.4f}-{max(tr):.4f}")
