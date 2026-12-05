"""The adapted models against the 6-mer ridge at 100% labels, in Settings A to D.
results/g5_bootstrap_v2.csv compares only the zero-shot parent and scratch with the ridge. This script adds the
linear probe, (d) and (b). It uses the method of g5_bootstrap.py: the seed rule, the same 1 Mb block-bootstrap
resamples, the seed-inclusive interval and the labels. It also applies the seed rule to validation MSE, as
g6_val_mirror.py does. These rows are an extra check, not part of the 137 planned comparisons.
Output: results/g5b_adapted_vs_ridge.csv.
Run: PYTHONPATH=src:scripts python scripts/g5b_adapted_vs_ridge.py"""
import numpy as np, pandas as pd
import xp
from g5_bootstrap import build, seed_stats, seed_incl, label, SEEDS, NBOOT, RIDGE, PROBE, DRES, BFT


def main():
    EXP, MS1, OUT, _ = xp.paths(); d = xp.D(); te = d.te; y = d.hsc[te]
    # The same block resamples as g5_bootstrap.py.
    blk = pd.factorize(d.block[te])[0]; nb = blk.max() + 1; cnt = np.bincount(blk, minlength=nb)
    I = np.random.RandomState(0).randint(0, nb, (NBOOT, nb)); den = cnt[I].sum(1)
    E = build(OUT, EXP, d); rows = []
    for st in "ABCD":
        S = E[st]
        for a in (PROBE, DRES, BFT):
            ka = [(a, 1.0, s) for s in SEEDS]; kb = [(RIDGE, 1.0, s) for s in SEEDS]
            if not all(k in S for k in ka + kb): continue   # Setting D has no probe
            P = {k: np.asarray(S[k].load(), float) for k in ka + kb}
            for k in ka + kb:   # the saved predictions give the test MSE of the result CSVs
                assert abs(float(((P[k] - y) ** 2).mean()) - float(S[k].test)) < 1e-4, k
            diff = np.mean([(P[x] - y) ** 2 - (P[z] - y) ** 2 for x, z in zip(ka, kb)], 0)
            boot = np.bincount(blk, weights=diff, minlength=nb)[I].sum(1) / den
            n, mean, sd, signs, rule = seed_stats([S[x].test - S[z].test for x, z in zip(ka, kb)])
            df, lo, hi = seed_incl(mean, sd, boot.std(ddof=1), n)
            _, mean_v, _, _, rule_v = seed_stats([S[x].val - S[z].val for x, z in zip(ka, kb)])
            agree = (rule_v == "real" and rule == "real" and np.sign(mean_v) == np.sign(mean)) or (rule_v != "real" and rule != "real")
            rows.append(dict(setting=st, frac=1.0, comparison=f"{a} - {RIDGE}", n_seeds=n, mean_diff=round(mean, 6), sd_diff=round(sd, 6),
                             seed_signs=signs, seed_rule=rule, si_lo=round(lo, 6), si_hi=round(hi, 6), label=label(rule, lo, hi),
                             mean_diff_val=round(mean_v, 6), seed_rule_val=rule_v, agree=bool(agree)))
    R = pd.DataFrame(rows)
    R.to_csv(f"{OUT}/g5b_adapted_vs_ridge.csv", index=False)
    pd.set_option("display.width", 250); print(R.to_string())


if __name__ == "__main__": main()
