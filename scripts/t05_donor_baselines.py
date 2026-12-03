"""Baselines for the donor hold-out + classical analogue of the parent (ridge trained on MPP, used zero-shot for HSC). CPU.
-> results/t05_donor_baselines.csv"""
import numpy as np, pandas as pd
import xp
EXP, MS1, OUT, _rest = xp.paths()
d = xp.D(); tr, va, te = d.tr, d.va, d.te; K6 = np.load(f"{EXP}/data/processed/feat_k6_c500.npy", mmap_mode="r")
Xtr, Xva, Xte = (np.asarray(K6[i], np.float32) for i in (tr, va, te)); AL = (1e3, 3e3, 1e4, 3e4, 1e5, 3e5)
A = ("2596,4983", "2596,6792", "2596,7256"); B = ("6792,7256", "4983,7256", "4983,6792"); rows = []
def ridge(ytr_all, yva_all):
    rp, al, _ = xp.ridge_select(Xtr, ytr_all[tr], Xva, yva_all[va], alphas=AL, by="mse"); return rp.predict(Xte, al[0])[:, 0]
pm = ridge(d.mpp, d.mpp); rows.append(dict(split="full", method="6-mer ridge trained on MPP, zero-shot", test_mse=xp.mse(pm, d.hsc[te]), test_r=xp.r(pm, d.hsc[te])))
ph = ridge(d.hsc, d.hsc); rows.append(dict(split="full", method="6-mer ridge trained on HSC (100%)", test_mse=xp.mse(ph, d.hsc[te]), test_r=xp.r(ph, d.hsc[te])))
for j in range(3):
    P = np.load(f"{EXP}/data/processed/parent13_base_s{j}.npy")[:, 1]
    for k, dn in (("A", A[j]), ("B", B[j])):
        sub = [c for c in d.H if any(x in c for x in dn.split(","))]; rest = [c for c in d.H if c not in sub]
        ytr, yte = d.cpm[sub].mean(1).values, d.cpm[rest].mean(1).values
        for nm, p in (("train mean", np.full(len(te), ytr[tr].mean())), ("zero-shot parent", P[te]), ("6-mer ridge", ridge(ytr, ytr)), ("observed train-donor HSC (oracle)", ytr[te]), ("observed MPP, all donors (oracle)", d.mpp[te])):
            rows.append(dict(split=f"d{k}{j}", method=nm, test_mse=xp.mse(p, yte[te]), test_r=xp.r(p, yte[te]) if p.std() > 0 else 0, n_train_samples=len(sub), n_test_samples=len(rest)))
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/t05_donor_baselines.csv", index=False); print(R.round(4).to_string())
