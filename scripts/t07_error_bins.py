"""Error analysis (Figure 3): where does transfer help? Test MSE per bin for several models, mean over 3 seeds, plus paired differences.
Bins (quintiles on test peaks): (i) accessibility = mean observed level over the 12 non-HSC cell types (not the target itself),
(ii) GC content of the central 500 bp, (iii) HSC-specificity = signed GC-corrected (HSC - MPP). -> results/t07_error_bins.csv"""
import numpy as np, pandas as pd, sys
import xp
EXP, MS1, OUT, _rest = xp.paths()
import argparse; _a = argparse.ArgumentParser(); _a.add_argument("--setting", default="A", choices=["A", "C"]); SETTING = _a.parse_known_args(_rest)[0].setting   # C = dilated CNN, 1 kb (t09_dres1k.csv)
d = xp.D(); T = xp.targets(); te = d.te; H = d.hsc[te]
O, N = "../final_project/runs", "runs"
def preds_C(s):   # setting C (dres, 1 kb): parent = parentMPP_dres1k_s{s}.npz test predictions; run folders as in t09_dres1k.csv (tag _dres1k, no _pp)
    L = lambda p: np.load(p if p.startswith(OUT) else xp.res(p)).ravel(); R = "runs"
    return {"zero-shot parent": np.load(f"{EXP}/data/processed/parentMPP_dres1k_s{s}.npz")["te"],
            "(a) scratch 1%": L(f"{R}/scratch_f0.01_s{s}_dres1k/test_preds.npy"), "(a) scratch 100%": L(f"{R}/scratch_f1.0_s{s}_dres1k/test_preds.npy"),
            "(b) fine-tune 1%": L(f"{R}/finetune_f0.01_s{s}_dres1k/test_preds.npy"), "(b) fine-tune 100%": L(f"{R}/finetune_f1.0_s{s}_dres1k/test_preds.npy"),
            "(d) residual 1%": L(f"{R}/residual_f0.01_s{s}_dres1k/test_preds.npy"), "(d) residual 100%": L(f"{R}/residual_f1.0_s{s}_dres1k/test_preds.npy"),
            "6-mer ridge 1%": L(f"{OUT}/t01_preds/ridge6_f0.01_s{s}.npy"), "6-mer ridge 100%": L(f"{OUT}/t01_preds/ridge6_f1.0_s{s}.npy")}
def preds(s):
    if SETTING == "C": return preds_C(s)
    pp = "" if s == 0 else "_pp"; L = lambda p: np.load(p if p.startswith(OUT) else xp.res(p)).ravel()
    return {"zero-shot parent": np.load(f"{EXP}/data/processed/parent13_base_s{s}.npy")[te, 1],
            "(a) scratch 1%": L(f"{O}/scratch_f0.01_s{s}/test_preds.npy"), "(a) scratch 100%": L(f"{O}/scratch_f1.0_s{s}/test_preds.npy"),
            "(b) fine-tune 1%": L(f"{O}/finetune_f0.01_s{s}{pp}/test_preds.npy"), "(b) fine-tune 100%": L(f"{O}/finetune_f1.0_s{s}{pp}/test_preds.npy"),
            "(d) residual 1%": L(f"{O}/residual_f0.01_s{s}{pp}/test_preds.npy"), "(d) residual 100%": L(f"{O}/residual_f1.0_s{s}{pp}/test_preds.npy"),
            "6-mer ridge 1%": L(f"{OUT}/t01_preds/ridge6_f0.01_s{s}.npy"), "6-mer ridge 100%": L(f"{OUT}/t01_preds/ridge6_f1.0_s{s}.npy")}
BINS = {"accessibility (mean of other 12 types)": d.Y.drop(columns="HSC").mean(1).values[te], "GC content": T["gc"][te], "HSC - MPP (GC-corrected)": T["delta_gc"][te]}
rows = []
for bn, v in BINS.items():
    q = pd.qcut(v, 5, labels=False)
    for s in range(3):
        P = preds(s)
        for b in range(5):
            m = q == b
            for k, p in P.items(): rows.append(dict(bin_by=bn, bin=b + 1, lo=v[m].min(), hi=v[m].max(), seed=s, model=k, mse=float(((p - H)[m] ** 2).mean()), bias=float((p - H)[m].mean()), var_y=float(H[m].var()), mean_y=float(H[m].mean())))
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/t07_error_bins.csv" if SETTING == "A" else f"{OUT}/t07_error_bins_dres1k.csv", index=False)
pd.set_option("display.width", 250)
for bn in BINS:
    g = R[R.bin_by == bn]; t = g.groupby(["model", "bin"]).mse.mean().unstack().round(3); print("\n==", bn, "| bin edges:", g.groupby("bin").lo.min().round(2).tolist(), "| mean HSC per bin:", g.groupby("bin").mean_y.mean().round(2).tolist()); print(t.to_string())
    w = g.pivot_table(index=["bin", "seed"], columns="model", values="mse")
    for a, b in (("(d) residual 1%", "(a) scratch 1%"), ("(d) residual 100%", "zero-shot parent"), ("(b) fine-tune 100%", "zero-shot parent"), ("(d) residual 100%", "(a) scratch 100%")):
        dd = (w[a] - w[b]).groupby(level=0).agg(["mean", "std"]); print(f"  {a} - {b}: " + "  ".join(f"{m:+.3f}±{s:.3f}" for m, s in dd.values))
    bz = g.groupby(["model", "bin"]).bias.mean().unstack().round(3); print("  bias (pred - obs), zero-shot parent:", bz.loc["zero-shot parent"].tolist(), "| (d) 100%:", bz.loc["(d) residual 100%"].tolist(), "| scratch 100%:", bz.loc["(a) scratch 100%"].tolist())
