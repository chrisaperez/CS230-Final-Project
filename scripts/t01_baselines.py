"""Baselines (6-mer ridge, train mean, observed MPP, zero-shot outputs of the parent) at every fraction x seed on the SAME peak subsets train.py uses. CPU only.
Rows -> results/t01_baselines.csv ; ridge test predictions -> results/t01_preds/. Selection (ridge penalty) on validation MSE."""
import numpy as np, pandas as pd, os
from data import CELL_TYPES
import xp
EXP, MS1, OUT, _rest = xp.paths()
d = xp.D(); tr, va, te = d.tr, d.va, d.te; H, M = d.hsc, d.mpp
K6 = np.load(f"{EXP}/data/processed/feat_k6_c500.npy", mmap_mode="r")
os.makedirs(f"{OUT}/t01_preds", exist_ok=True); rows = []
def add(method, frac, seed, pv, pt, **kw):
    rows.append(dict(method=method, frac=frac, seed=seed, val_mse=xp.mse(pv, H[va]), val_r=xp.r(pv, H[va]) if np.std(pv) > 0 else 0.0,
                     test_mse=xp.mse(pt, H[te]), test_r=xp.r(pt, H[te]) if np.std(pt) > 0 else 0.0, **kw))
add("observed MPP (oracle, not a sequence model)", 0, -1, M[va], M[te])
for s in range(3):
    P = np.load(f"{EXP}/data/processed/parent13_base_s{s}.npy")
    for j, ct in enumerate(CELL_TYPES):
        if ct != "HSC": add(f"zero-shot head: {ct}", 0, s, P[va, j], P[te, j], r_obs_ct_vs_hsc=xp.r(d.Y[ct].values[te], H[te]))
    for f in (0.01, 0.03, 0.1, 0.3, 1.0):
        np.random.seed(s); sub = tr if f >= 1 else np.random.choice(tr, max(1, int(len(tr) * f)), replace=False)   # same call as train.py
        mu = H[sub].mean(); add("train mean", f, s, np.full(len(va), mu), np.full(len(te), mu), n=len(sub))
        a, b = np.polyfit(P[sub, 1], H[sub], 1); add("parent + affine (2 params)", f, s, a * P[va, 1] + b, a * P[te, 1] + b, n=len(sub), slope=a, icpt=b)
        Xs = np.asarray(K6[np.sort(sub)], np.float32); ys = H[np.sort(sub)]
        rp, al, sc = xp.ridge_select(Xs, ys, np.asarray(K6[va], np.float32), H[va], alphas=(10, 100, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6), by="mse")
        pv, pt = rp.predict(np.asarray(K6[va], np.float32), al[0])[:, 0], rp.predict(np.asarray(K6[te], np.float32), al[0])[:, 0]
        add("6-mer ridge", f, s, pv, pt, n=len(sub), alpha=al[0]); np.save(f"{OUT}/t01_preds/ridge6_f{f}_s{s}.npy", pt.astype(np.float32))
        print(s, f, rows[-1]["test_mse"], rows[-1]["test_r"], al[0], flush=True)
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/t01_baselines.csv", index=False)
g = R[R.frac > 0].groupby(["method", "frac"])[["val_mse", "test_mse", "test_r"]].agg(["mean", "std"]).round(4); print(g.to_string())
z = R[R.frac == 0].groupby("method")[["val_mse", "test_mse", "test_r", "r_obs_ct_vs_hsc"]].mean().round(4).sort_values("test_mse"); print(z.to_string())
