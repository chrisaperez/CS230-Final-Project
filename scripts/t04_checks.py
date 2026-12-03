"""Noise ceiling of the HSC labels, size of the HSC - MPP signal, and leakage checks (duplicate sequences across splits, untrained-network baseline). CPU only. -> results/t04_checks.json"""
import numpy as np, pandas as pd, json, hashlib, itertools
from data import CELL_TYPES
import xp
EXP, MS1, OUT, _rest = xp.paths()
d = xp.D(); T = xp.targets(); te, tr, va = d.te, d.tr, d.va; H, M = d.hsc, d.mpp; out = {}
C = d.cpm
# ---- reliability of the HSC level (7 samples): all 35 splits into 3 vs 4 samples, Spearman-Brown to the full mean
rs = []
for a in itertools.combinations(range(7), 3):
    b = [i for i in range(7) if i not in a]; rs.append(xp.r(C[[d.H[i] for i in a]].mean(1).values[te], C[[d.H[i] for i in b]].mean(1).values[te]))
rh = float(np.mean(rs)); rel = 2 * rh / (1 + rh); var_h = float(H[te].var())
out["level"] = dict(split_half_r=rh, reliability=rel, ceiling_r=rel ** .5, var_hsc_test=var_h, noise_var=(1 - rel) * var_h)
# ---- reliability of delta = HSC - MPP, donor-paired halves (each half has HSC and MPP from the same 2 donors)
for suf, nm in (("", "delta_gc"), ("_raw", "delta_raw")):
    rab = [xp.r(T[f"xA{k}{suf}"][te], T[f"xB{k}{suf}"][te]) for k in range(3)]; r_ = float(np.mean(rab)); rl = 2 * r_ / (1 + r_)
    out[nm] = dict(half_r=rab, mean_half_r=r_, reliability=rl, ceiling_r=rl ** .5)
dl = (H - M)[te]; out["delta_var"] = dict(var=float(dl.var()), mean=float(dl.mean()), mse_obsMPP_as_HSC=xp.mse(M[te], H[te]), frac_of_hsc_var=float(dl.var() / var_h),
                                          reproducible_var=float(dl.var() * out["delta_raw"]["reliability"]))
# ---- budget of the zero-shot parent's error: MSE(P,H) = MSE(P,M) + MSE(M,H) + 2*mean((P-M)(M-H))
B = []
for s in range(3):
    P = np.load(f"{EXP}/data/processed/parent13_base_s{s}.npy")[:, 1]
    B.append(dict(seed=s, mse_parent_vs_hsc=xp.mse(P[te], H[te]), mse_parent_vs_mpp=xp.mse(P[te], M[te]), mse_mpp_vs_hsc=xp.mse(M[te], H[te]),
                  cross=float(2 * ((P - M) * (M - H))[te].mean()), r_parent_vs_mpp=xp.r(P[te], M[te]), r_parent_vs_hsc=xp.r(P[te], H[te]),
                  r_parentresid_vs_delta=xp.r((H - P)[te], (H - M)[te]), var_resid_target=float((H - P)[te].var())))
out["parent_budget"] = B
# ---- leakage checks
S = np.asarray(xp.seq(1000)); chrom = d.coords.chr.values
out["split_chroms"] = {k: sorted(set(chrom[i])) for k, i in (("train", tr), ("val", va), ("test", te))}
hs = np.array([hashlib.md5(S[i].tobytes()).hexdigest() for i in range(len(S))])
st = set(hs[tr]); out["exact_dup_seq"] = dict(test_in_train=int(sum(h in st for h in hs[te])), val_in_train=int(sum(h in st for h in hs[va])), n_unique=len(set(hs)), n=len(hs))
# overlap of 1 kb windows between splits is impossible across chromosomes; within-split neighbours closer than 1 kb:
co = d.coords; mid = ((co.start + co.end) // 2).values
out["untrained_hsc_head_r_vs_hsc_test"] = [xp.r(np.load(f"{EXP}/data/processed/parent13_base_s{s}.npy")[te, 0], H[te]) for s in range(3)]
sm = pd.read_csv(f"{EXP}/data/processed/samples.csv"); sm = sm[sm.normal & sm.ct.isin(["HSC", "MPP"])]
out["donor_table"] = sm.groupby(["donorid", "ct"]).size().unstack(fill_value=0).to_dict("index")
json.dump(out, open(f"{OUT}/t04_checks.json", "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
