"""Second source of uncertainty: which test peaks we happened to get. Seed sd (t03) measures training noise only.
For each comparison and fraction: per-peak squared-error difference averaged over the 3 seeds, then a 1 Mb block bootstrap
(2000 resamples of genomic blocks) of the mean difference. Output: results/t10_bootstrap.csv.
Run: PYTHONPATH=src python src/t10_bootstrap.py"""
import numpy as np, pandas as pd, os
import xp
EXP, MS1, OUT, _rest = xp.paths()
d = xp.D(); te = d.te; y = d.hsc[te]; blk = pd.factorize(d.block[te])[0]; nb = blk.max() + 1; cnt = np.bincount(blk, minlength=nb)
PAR = [np.load(f"{EXP}/data/processed/parent13_base_s{s}.npy")[te, 1] for s in range(3)]
R = pd.read_csv(f"{OUT}/t03_runs.csv"); R["variant"] = R.variant.fillna("")
def pred(method, f, s):
    if method == "zero-shot parent": return PAR[s]
    if method == "6-mer ridge": return np.load(f"{OUT}/t01_preds/ridge6_f{f}_s{s}.npy").ravel()
    q = R[(R.method == method) & (R.variant == "") & (R.frac == f) & (R.seed == s)]
    if len(q) != 1 or not isinstance(q.run.iloc[0], str): return None
    return np.load(xp.res(q.run.iloc[0]) + "/test_preds.npy").ravel()
def boot(diff, n=2000, seed=0):
    S = np.bincount(blk, weights=diff, minlength=nb); rng = np.random.RandomState(seed); I = rng.randint(0, nb, (n, nb))
    m = S[I].sum(1) / cnt[I].sum(1); return diff.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)
PAIRS = [("(d) residual", "zero-shot parent"), ("(b) fine-tune", "zero-shot parent"), ("linear probe", "zero-shot parent"), ("(b) fine-tune", "(d) residual"),
         ("zero-shot parent", "(a) scratch"), ("zero-shot parent", "(a) scratch, tuned"), ("zero-shot parent", "6-mer ridge"), ("(a) scratch", "6-mer ridge"), ("(a) scratch, tuned", "6-mer ridge")]
rows = []
for a, b in PAIRS:
    for f in (0.01, 0.03, 0.1, 0.3, 1.0):
        D = []
        for s in range(3):
            pa, pb = pred(a, f, s), pred(b, f, s)
            if pa is None or pb is None: break
            D.append((pa - y) ** 2 - (pb - y) ** 2)
        if len(D) < 3: continue
        m, lo, hi = boot(np.mean(D, 0)); rows.append(dict(first=a, second=b, frac=f, diff_mse=m, lo=lo, hi=hi, excludes_zero=bool(lo > 0 or hi < 0)))
T = pd.DataFrame(rows).round(4); T.to_csv(f"{OUT}/t10_bootstrap.csv", index=False); print(T.to_string())
