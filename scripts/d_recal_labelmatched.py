"""Label-matched recalibrated parent for Setting D (ctx4k, dres CNN, 4 kb).
For each seed s and fraction f: the training subset is drawn exactly as train.py / t01_baselines.py / t11_affine_parent.py do
(np.random.seed(s); np.random.choice(train_peaks, int(len(train_peaks) * f), replace=False)); the parent's MPP-head prediction is made for those peaks
from the saved pretrain (../final_project/runs/multitask_f1.0_s{s}_dres_ctx4k_noHSC/model.pt, resolved by xp.res; CPU), and y = intercept + slope * prediction is fitted by
least squares of the HSC level on the prediction (np.polyfit) using only those peaks.
Fractions: 0.01 and 0.1 are exact. 0.1's subset contains 0.01's (same seed => same permutation prefix; asserted). 1.0 would need the parent's predictions for all 125,578
training peaks at 4 kb (about 22 s per 256 peaks on this CPU, hours per seed), so the 1.0 row is fitted on the 10% subset of the same seed instead
(fit_on = 'train 10% subset (approximation of the full training set)'); it is an approximation of the label-matched fit, not the exact one.
Also writes the parent's training-subset predictions to .cache/recal_lm_cache/ (cache, deterministic).
Output: results/d_recal_labelmatched.csv (which, seed, frac, fit_on, n_fit, slope, intercept).
Run: PYTHONPATH=src:scripts python scripts/d_recal_labelmatched.py"""
import os, numpy as np, pandas as pd, torch, torch.nn.functional as F
import xp
torch.set_num_threads(3)
EXP, MS1, OUT, _rest = xp.paths()
from data import CELL_TYPES
from models import ARCHS
d = xp.D(); H = d.hsc; tr = d.tr; CACHE = ".cache/recal_lm_cache"; os.makedirs(CACHE, exist_ok=True)
SEQ = np.load(f"{EXP}/data/processed/seq_idx_uint8_4000.npy", mmap_mode="r"); EB = 256; rows = []
def subset(s, f): np.random.seed(s); return np.random.choice(tr, int(len(tr) * f), replace=False)
for s in range(3):
    sub1, sub10 = subset(s, 0.01), subset(s, 0.1); assert set(sub1) <= set(sub10)
    cf = f"{CACHE}/ctx4k_s{s}_f0.1.npy"
    if os.path.exists(cf): p10 = np.load(cf)
    else:
        m = ARCHS["dres"](len(CELL_TYPES)); m.load_state_dict(torch.load(xp.res(f"../final_project/runs/multitask_f1.0_s{s}_dres_ctx4k_noHSC/model.pt"), map_location="cpu")); m.eval(); o = np.argsort(sub10); out = []
        with torch.no_grad():
            for i in range(0, len(o), EB):
                x = torch.from_numpy(np.asarray(SEQ[sub10[o[i:i + EB]]])).long(); out.append(m(F.one_hot(x, 5)[..., :4].permute(0, 2, 1).float())[:, 1].numpy())
        p10 = np.empty(len(sub10)); p10[o] = np.concatenate(out); np.save(cf, p10); print("seed", s, "predicted", len(p10), flush=True)
    pos = {int(k): i for i, k in enumerate(sub10)}
    for f, sub, src in ((0.01, sub1, "train subset (exact)"), (0.1, sub10, "train subset (exact)"), (1.0, sub10, "train 10% subset (approximation of the full training set)")):
        p = p10[[pos[int(k)] for k in sub]]; b, a = np.polyfit(p, H[sub], 1); rows.append(dict(which="ctx4k", seed=s, frac=f, fit_on=src, n_fit=len(sub), slope=b, intercept=a))
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/d_recal_labelmatched.csv", index=False); print(R.to_string())
