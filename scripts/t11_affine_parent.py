"""Is the adaptation gain on dres just recalibration? Zero-shot parent + 2-parameter affine fit (slope, intercept) on the same
labelled subset each method saw (falls back to validation peaks if train predictions are not cached). -> results/t11_affine_parent.csv"""
import numpy as np, pandas as pd, xp
EXP, MS1, OUT, _rest = xp.paths()
d = xp.D(); H = d.hsc; tr, va, te = d.tr, d.va, d.te
rows = []
for w in ("dres1k", "ctx4k"):
    for s in range(3):
        z = np.load(f"{EXP}/data/processed/parentMPP_{w}_s{s}.npz")
        if s == 0: print(w, {k: z[k].shape for k in z.files})
        p = np.full(len(H), np.nan)
        if len(z.files) == 1 and len(z[z.files[0]]) == len(H): p = z[z.files[0]].astype(float)
        else:
            for k, idx in (("va", va), ("te", te), ("tr", tr)):
                if k in z.files: p[idx] = z[k]
        for f in (0.01, 0.1, 1.0):
            np.random.seed(s); sub = np.random.choice(tr, int(len(tr) * f), replace=False)
            fit, src = (va, "val") if np.isnan(p[sub]).any() else (sub, "train subset")
            b, a = np.polyfit(p[fit], H[fit], 1); q = a + b * p[te]
            rows.append(dict(which=w, seed=s, frac=f, fit_on=src, slope=b, intercept=a, zero_shot=np.mean((p[te] - H[te]) ** 2), affine=np.mean((q - H[te]) ** 2)))
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/t11_affine_parent.csv", index=False)
print(R.groupby(["which", "frac", "fit_on"])[["slope", "intercept", "zero_shot", "affine"]].agg(["mean", "std"]).round(4).to_string())
