"""Paired comparisons with seed statistics and 1 Mb block-bootstrap CIs for settings A-D (generalises t10_bootstrap.py).
Method (as t10): per-peak squared-error difference (first minus second), averaged over the 3 seeds, then 2000 resamples of 1 Mb genomic
blocks of the test peaks (RandomState(0), the same index matrix for every comparison); percentile 95% CI of the mean difference.
Seed statistics: seed s of a transfer method / scratch / ridge is paired with the pretrain (zero-shot parent) of seed s, as in t03/t09;
mean_diff, sd_diff, signs come from the seed-level test MSE of the result CSVs (sd = sample sd, ddof 1, of the 3 paired seed differences).
Labels: real = 3/3 seeds same sign and |mean| > 2 sd and CI excludes 0; no measurable difference = seed rule 'noise' and CI inside
[-0.01, +0.01]; otherwise inconclusive. beats_ok = |mean_diff| >= 0.04 and label real (the sign of mean_diff says who is better; negative = first is better).

Settings (inputs, all relative to the project root; override roots with --exp_root/--ms1_root/--out_dir):
  A  results/t03_runs.csv                  parent = data/processed/parent13_base_s{s}.npy column 1 (MPP head); ridge = results/t01_preds
  B  results/t09_base27.csv                parent = data/processed/parentMPP_base27_s{s}.npz ('te'); scratch (a) = lr 2.7e-3 runs (t09 variant ''),
                                           'scratch, tuned' = per-fraction best mean-validation cell of the t03 grid (t03_summary.py, picks in t03_runs.csv column 'picked')
  C  results/t09_dres1k.csv                parent = parentMPP_dres1k_s{s}.npz
  D  results/t09_ctx4k.csv + results/t11_affine_parent.csv   parent = parentMPP_ctx4k_s{s}.npz; recalibrated parent = slope * parent + intercept
                                           (2 parameters fitted on the validation peaks, t11 columns slope/intercept)
Output: results/g5_bootstrap_v2.csv (v2 = seed-inclusive interval; the v1 labels are kept in columns label_v1/beats_ok_v1);
smoke check (setting A vs results/t10_bootstrap.csv) printed to stdout.
Run: PYTHONPATH=src:scripts python scripts/g5_bootstrap.py"""
import os, sys, numpy as np, pandas as pd
from scipy import stats
import xp

FR = (0.01, 0.03, 0.1, 0.3, 1.0); SEEDS = (0, 1, 2); NBOOT = 2000
RECAL_LM = "recalibrated parent (label-matched)"
ZS, RECAL, RIDGE, SC, SCT, PROBE, DRES, BFT = "zero-shot parent", "recalibrated parent", "6-mer ridge", "(a) scratch", "(a) scratch, tuned", "linear probe", "(d) residual", "(b) fine-tune"

class Ent:
    """One (entity, fraction, seed): validation and test MSE as in the result CSVs, and a loader for the per-peak test predictions."""
    def __init__(self, val, test, load): self.val, self.test, self.load = val, test, load

def build(OUT, EXP, d):
    """Return {setting: {(entity, frac, seed): Ent}} (frac = 0.0 for frac-independent entities)."""
    te = d.te; H = d.hsc; E = {}
    T03 = pd.read_csv(f"{OUT}/t03_runs.csv"); T03["variant"] = T03.variant.fillna("")
    BL = pd.read_csv(f"{OUT}/t01_baselines.csv"); R6 = BL[BL.method == RIDGE]
    AFF = pd.read_csv(f"{OUT}/t11_affine_parent.csv")
    LM = pd.read_csv(f"{OUT}/d_recal_labelmatched.csv") if os.path.exists(f"{OUT}/d_recal_labelmatched.csv") else None
    def run_loader(path): return lambda: np.load(xp.res(path) + "/test_preds.npy").ravel()
    def add_runs(S, T, method, name, variant="", frac_ok=None):
        q = T[(T.method == method) & (T.variant == variant) & (T.frac > 0)]
        for _, r in q.iterrows():
            if isinstance(r.run, str): S[(name, float(r.frac), int(r.seed))] = Ent(r.val_mse, r.test_mse, run_loader(r.run))
    def add_ridge(S):
        for _, r in R6.iterrows(): S[(RIDGE, float(r.frac), int(r.seed))] = Ent(r.val_mse, r.test_mse, (lambda f=r.frac, s=int(r.seed): np.load(f"{OUT}/t01_preds/ridge6_f{f}_s{s}.npy").ravel()))
    # A
    S = {}
    for s in SEEDS:
        P = np.load(f"{EXP}/data/processed/parent13_base_s{s}.npy")[:, 1]; z = T03[(T03.method == ZS) & (T03.seed == s) & (T03.frac == 0)].iloc[0]
        S[(ZS, 0.0, s)] = Ent(z.val_mse, z.test_mse, (lambda P=P: P[te]))
    for m, nm in ((SC, SC), (SCT, SCT), (PROBE, PROBE), (DRES, DRES), (BFT, BFT)): add_runs(S, T03, m, nm)
    add_ridge(S); E["A"] = S
    # B, C, D
    for st, w in (("B", "base27"), ("C", "dres1k"), ("D", "ctx4k")):
        T = pd.read_csv(f"{OUT}/t09_{w}.csv"); T["variant"] = T.variant.fillna(""); S = {}
        for s in SEEDS:
            z = np.load(f"{EXP}/data/processed/parentMPP_{w}_s{s}.npz"); r = T[(T.method == ZS) & (T.seed == s)].iloc[0]
            S[(ZS, 0.0, s)] = Ent(r.val_mse, r.test_mse, (lambda z=z: z["te"]))
            if st == "D":
                for _, a in AFF[(AFF.which == w) & (AFF.seed == s)].iterrows():
                    assert a.fit_on == "val"   # val MSE of the recalibrated parent is in-sample (see g6)
                    vm = float(np.mean((a.intercept + a.slope * z["va"] - H[d.va]) ** 2))
                    S[(RECAL, float(a.frac), s)] = Ent(vm, a.affine, (lambda z=z, a=a: a.intercept + a.slope * z["te"]))
                if LM is not None:   # label-matched recalibration (d_recal_labelmatched.py): fitted on the training subset of that fraction and seed; val MSE is out-of-sample
                    for _, a in LM[(LM.which == w) & (LM.seed == s)].iterrows():
                        S[(RECAL_LM, float(a.frac), s)] = Ent(float(np.mean((a.intercept + a.slope * z["va"] - H[d.va]) ** 2)), float(np.mean((a.intercept + a.slope * z["te"] - H[te]) ** 2)),
                                                              (lambda z=z, a=a: a.intercept + a.slope * z["te"]))
        for m in (SC, PROBE, DRES, BFT): add_runs(S, T, m, m)
        add_ridge(S)
        if st == "B":   # tuned scratch of t03 (best mean validation MSE per fraction over lr x budget), paired with the lr-2.7e-3 parents of B
            add_runs(S, T03, SCT, SCT)
        E[st] = S
    return E

def comparisons(st):
    """(first, second) in the order of the output table."""
    scr = [SC, SCT] if st in "AB" else [SC]; C = [(PROBE, ZS), (DRES, ZS), (BFT, ZS)]
    if st == "D": C += [(PROBE, RECAL), (DRES, RECAL), (BFT, RECAL), (PROBE, RECAL_LM), (DRES, RECAL_LM), (BFT, RECAL_LM)]   # *_LM rows only in the v2 outputs
    C += [(ZS, s) for s in scr] + [(ZS, RIDGE)] + [(s, RIDGE) for s in scr] + [(BFT, DRES)]
    return C

def seed_stats(x):
    x = np.asarray(x, float); n = len(x); mean = x.mean(); sd = x.std(ddof=1) if n > 1 else np.nan
    neg, pos = int((x < 0).sum()), int((x > 0).sum()); k, sg = (neg, "neg") if neg >= pos else (pos, "pos")
    real = n >= 3 and k == n and abs(mean) > 2 * sd
    return n, mean, sd, f"{k}/{n} {sg}", ("real" if real else "noise")

def seed_incl(mean, sd, se_block, n=3):
    """Seed-inclusive 95% interval (v2): mean +- t_df * sqrt(sd^2/n + se_block^2), Satterthwaite df = (a+b)^2 / (a^2 / (n-1)), a = sd^2/n, b = se_block^2."""
    a, b = sd ** 2 / n, se_block ** 2; df = (a + b) ** 2 / (a ** 2 / (n - 1)); h = stats.t.ppf(0.975, df) * np.sqrt(a + b); return df, mean - h, mean + h

def label(seed_rule, lo, hi):
    if seed_rule == "real" and (lo > 0 or hi < 0): return "real"
    if seed_rule == "noise" and lo >= -0.01 and hi <= 0.01: return "no measurable difference"
    return "inconclusive"

def main():
    EXP, MS1, OUT, _ = xp.paths(); d = xp.D(); te = d.te; y = d.hsc[te]
    blk = pd.factorize(d.block[te])[0]; nb = blk.max() + 1; cnt = np.bincount(blk, minlength=nb)
    I = np.random.RandomState(0).randint(0, nb, (NBOOT, nb)); den = cnt[I].sum(1)
    def boot(diff):
        S = np.bincount(blk, weights=diff, minlength=nb); m = S[I].sum(1) / den; return diff.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), m.std(ddof=1)
    E = build(OUT, EXP, d); cache = {}; worst = 0.0; rows = []
    def pred(st, key):
        k = (st,) + key
        if k not in cache:
            p = np.asarray(E[st][key].load(), float); assert p.shape == y.shape, (k, p.shape)
            nonlocal_worst[0] = max(nonlocal_worst[0], abs(float(((p - y) ** 2).mean()) - float(E[st][key].test))); cache[k] = p
        return cache[k]
    nonlocal_worst = [0.0]
    for st in "ABCD":
        S = E[st]
        for ci, (a, b) in enumerate(comparisons(st)):
            for f in FR:
                ka = [(a, 0.0 if a in (ZS,) else f, s) for s in SEEDS]; kb = [(b, 0.0 if b in (ZS,) else f, s) for s in SEEDS]
                if not all(k in S for k in ka + kb): continue
                dseed = [S[x].test - S[z].test for x, z in zip(ka, kb)]; dval = [S[x].val - S[z].val for x, z in zip(ka, kb)]
                D = np.mean([(pred(st, x) - y) ** 2 - (pred(st, z) - y) ** 2 for x, z in zip(ka, kb)], 0)
                mpeak, lo, hi, seb = boot(D); n, mean, sd, signs, rule = seed_stats(dseed); lab = label(rule, lo, hi); df, slo, shi = seed_incl(mean, sd, seb, n); lab2 = label(rule, slo, shi)
                rows.append(dict(setting=st, frac=f, comparison=f"{a} - {b}", n_seeds=n, mean_diff=mean, sd_diff=sd, seed_signs=signs, seed_rule=rule, ci_lo=lo, ci_hi=hi,
                                 label=lab, beats_ok=bool(abs(mean) >= 0.04 and lab == "real"), se_block=seb, df=df, si_lo=slo, si_hi=shi, label_v2=lab2,
                                 beats_ok_v2=bool(abs(mean) >= 0.04 and lab2 == "real"), _mean_peak=mpeak, _order=ci, _lm=RECAL_LM in (a, b)))
    R = pd.DataFrame(rows)
    # smoke: setting A against the t10 output (same method, same seed): per-peak mean and CI bounds at 4 decimals must be identical
    t10 = pd.read_csv(f"{OUT}/t10_bootstrap.csv"); t10["comparison"] = t10["first"] + " - " + t10["second"]
    m = t10.merge(R[R.setting == "A"], on=["comparison", "frac"], how="left")
    exact = bool(len(m) == len(t10) and m.mean_diff.notna().all()
                 and (m._mean_peak.round(4) == m.diff_mse).all() and (m.ci_lo.round(4) == m.lo).all() and (m.ci_hi.round(4) == m.hi).all())
    dm = float((m.mean_diff - m.diff_mse).abs().max())
    smoke = (f"SMOKE setting A vs {OUT}/t10_bootstrap.csv: {len(t10)} rows, all matched: {m.mean_diff.notna().all()}, per-peak mean / lo / hi equal at 4 decimals: {exact}\n"
             f"max |seed-level mean_diff - t10 diff_mse| = {dm:.2e}; max |mean per-peak squared error - CSV test_mse| over all loaded predictions = {nonlocal_worst[0]:.2e}\n")
    print(smoke)
    R = R.sort_values(["setting", "_order", "frac"], kind="stable").drop(columns=["_mean_peak", "_order"]).reset_index(drop=True)
    for c in ("mean_diff", "sd_diff", "ci_lo", "ci_hi", "se_block", "si_lo", "si_hi"): R[c] = R[c].round(6)
    R["df"] = R.df.round(3)
    V2 = R.rename(columns={"label": "label_v1", "beats_ok": "beats_ok_v1"}).rename(columns={"label_v2": "label", "beats_ok_v2": "beats_ok"}).drop(columns="_lm")
    V2["label_changed"] = np.where(V2.comparison.str.contains("label-matched"), "new row", np.where(V2.label != V2.label_v1, V2.label_v1 + " -> " + V2.label, ""))
    V2 = V2[["setting", "frac", "comparison", "n_seeds", "mean_diff", "sd_diff", "seed_signs", "seed_rule", "ci_lo", "ci_hi", "se_block", "df", "si_lo", "si_hi", "label", "beats_ok", "label_v1", "beats_ok_v1", "label_changed"]]
    V2.to_csv(f"{OUT}/g5_bootstrap_v2.csv", index=False); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); print(V2.to_string())
    old = V2[V2.label_changed != "new row"]; ch = old[old.label != old.label_v1]
    print(f"\nv1 rows: {len(old)}; labels changed v1 -> v2: {len(ch)}; by change:\n{ch.label_changed.value_counts().to_string()}\nv2 label counts (all rows incl. new): {V2.label.value_counts().to_dict()}; v1: {old.label_v1.value_counts().to_dict()}")
    sys.exit(0 if exact else 1)

if __name__ == "__main__": main()
