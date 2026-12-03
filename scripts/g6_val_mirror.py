"""Validation mirror of the paired comparisons of g5_bootstrap.py, seed rule only (validation per-peak predictions are not saved, so there is no bootstrap).
For every row of results/g5_bootstrap_v2.csv the same paired comparison is computed on validation MSE:
  trained runs: val_mse column of the result CSVs = validation HSC MSE at the selected epoch (entry of metrics.json 'log' with minimal val_sel,
                falling back to val_hsc_mse; t03_summary.py line 14 / t09_replication.py line 28);
  zero-shot parent: val_mse of the result CSVs (MSE of the MPP head on the validation peaks); 6-mer ridge: val_mse of results/t01_baselines.csv (penalty chosen on it);
  recalibrated parent (setting D): MSE on the validation peaks of slope * parent + intercept, where slope/intercept were fitted on those same validation
                peaks (results/t11_affine_parent.csv, fit_on = val), i.e. in-sample.
Bias: validation MSE at the selected epoch is optimistically biased for trained models (the epoch was selected on it; the tuned scratch is additionally the
best grid cell on mean validation MSE) and for the recalibrated parent (fitted on it); it is unbiased for the zero-shot parent and the ridge.
Columns: mean_diff_val, sd_val (sd of the 3 paired seed differences, ddof 1), seed_rule_val (real = 3/3 same sign and |mean| > 2 sd; else noise),
test_label (label of results/g5_bootstrap_v2.csv), seed_rule_test, agree (the seed rule on validation equals the seed rule on test, i.e. both 'real'
with the same sign of the mean difference or both not 'real').
Output: results/g6_val_mirror_v2.csv.
Rows 'recalibrated parent (label-matched)' (setting D): the affine is fitted on training peaks, so its validation MSE is out-of-sample.  Run: PYTHONPATH=src:scripts python scripts/g6_val_mirror.py"""
import sys, numpy as np, pandas as pd
import xp
from g5_bootstrap import build, seed_stats, SEEDS, ZS, RECAL

def mirror(E, G, v2):
    rows = []
    for _, g in G.iterrows():
        a, b = g.comparison.split(" - "); S = E[g.setting]
        ka = [(a, 0.0 if a == ZS else g.frac, s) for s in SEEDS]; kb = [(b, 0.0 if b == ZS else g.frac, s) for s in SEEDS]
        n, mean, sd, signs, rule = seed_stats([S[x].val - S[z].val for x, z in zip(ka, kb)])
        same_sign = np.sign(mean) == np.sign(g.mean_diff)
        if v2: agree = (rule == "real" and g.seed_rule == "real" and same_sign) or (rule != "real" and g.seed_rule != "real")   # a claim needs the seed rule on validation to match the one on test
        else: agree = (g.label == "real" and rule == "real" and same_sign) or (g.label != "real" and rule != "real")
        r = dict(setting=g.setting, frac=g.frac, comparison=g.comparison, mean_diff_val=round(mean, 6), sd_val=round(sd, 6), seed_rule_val=rule)
        if v2: r["seed_rule_test"] = g.seed_rule
        r.update(test_label=g.label, agree=bool(agree), seed_signs_val=signs, mean_diff_test=g.mean_diff, n_seeds=n); rows.append(r)
    return pd.DataFrame(rows)

def main():
    EXP, MS1, OUT, _ = xp.paths(); d = xp.D(); E = build(OUT, EXP, d); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    R = mirror(E, pd.read_csv(f"{OUT}/g5_bootstrap_v2.csv"), True); R.to_csv(f"{OUT}/g6_val_mirror_v2.csv", index=False)
    print("== g6_val_mirror_v2.csv (agree rule: seed rule on validation vs seed rule on test)")
    print(R.to_string()); print(f"\nagree: {int(R.agree.sum())} of {len(R)}"); print("disagree:\n" + R[~R.agree].to_string())

if __name__ == "__main__": main()
