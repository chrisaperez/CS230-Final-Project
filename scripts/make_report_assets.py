"""Report assets: LaTeX tables, number macros, macro index and figures. Deterministic, CPU only (threads capped at 3).

Run (project root):
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts python scripts/make_report_assets.py

Inputs (project-relative):
  results/: g5_bootstrap_v2.csv, g6_val_mirror_v2.csv, t03_runs.csv, t09_base27.csv, t09_dres1k.csv, t09_ctx4k.csv,
    g5b_adapted_vs_ridge.csv, t01_baselines.csv, t11_affine_parent.csv, d_recal_labelmatched.csv, c1_calibration.csv, c2_epoch_selection.csv,
    t03_donor.csv, t04_checks.json, t07_error_bins.csv (A), t07_error_bins_dres1k.csv (C)
  $EXP_ROOT/data/ (peak table via xp.D(); parentMPP_ctx4k_s{0,1,2}.npz for the recalibrated parent of Setting D)
  Run directories (metrics.json) named in the 'run' column of t03_runs.csv / t09_*.csv, resolved by xp.res (under $MS1_ROOT/runs or $EXP_ROOT/runs);
    the architecture ablation runs $MS1_ROOT/runs/scratch_f1.0_s*_{base_ema,...,dres_ctx4k};
    $EXP_ROOT/data/processed/debug_train_hsc_{bn,ln,gn}.json (BatchNorm / LayerNorm / GroupNorm comparison, validation entries only)
  runs/G4_Rc_*/ (three runs retrained on this machine to check reproducibility) and runs/G4_sanity_shuffled_f1.0_s0_r2/ (shuffled-label control),
    results/g4_ra_comparison.txt (regenerated vs original result files), results/g4_untrained_composition.txt (untrained networks and GC/CpG baseline),
    results/test_use_counts.md (number of training runs that wrote test metrics)
Outputs: report/generated/{table1,table_valmirror,table2_explored}.tex, macros.tex, macros_index.md;
         report/figures/{fig1_learning_curve,fig2_parent_identity,fig3_error_bins}.pdf; results/assets_trace.txt (trace/consistency log)."""
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[_k] = "3"
os.environ.setdefault("MPLCONFIGDIR", ".cache/mplcfg")   # matplotlib cache outside the user's home
import sys, re, json, math
sys.path[:0] = ["src", "scripts"]
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import xp

RES = "results"; GEN = "report/generated"; FIG = "report/figures"
os.makedirs(GEN, exist_ok=True); os.makedirs(FIG, exist_ok=True)
FRN = {0.01: "One", 0.03: "Three", 0.1: "Ten", 0.3: "Thirty", 1.0: "Hundred"}
FRP = {0.01: "1\\%", 0.03: "3\\%", 0.1: "10\\%", 0.3: "30\\%", 1.0: "100\\%"}
TRACE = []   # lines for assets_trace.txt

def trace(s): TRACE.append(s)
def csv(name):
    d = pd.read_csv(f"{RES}/{name}")
    d["variant"] = d["variant"].astype(object).where(d["variant"].notna(), "") if "variant" in d.columns else ""
    return d
def sd1(x): x = np.asarray(x, float); return float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")

# ------------------------------------------------------------------ inputs
T03, B27, DR, CX = csv("t03_runs.csv"), csv("t09_base27.csv"), csv("t09_dres1k.csv"), csv("t09_ctx4k.csv")
BL, AFF, LMF = csv("t01_baselines.csv"), csv("t11_affine_parent.csv"), csv("d_recal_labelmatched.csv")
G5, G6 = csv("g5_bootstrap_v2.csv"), csv("g6_val_mirror_v2.csv")
C1, C2, DON = csv("c1_calibration.csv"), csv("c2_epoch_selection.csv"), csv("t03_donor.csv")
T04 = json.load(open(f"{RES}/t04_checks.json"))
d = xp.D(); H = d.hsc; TE, VA, TR = d.te, d.va, d.tr
SEEDS = (0, 1, 2)

def cell(df, method, frac, variant=""):
    q = df[(df.method == method) & (df.variant == variant) & np.isclose(df.frac, frac)].sort_values("seed")
    if len(q) == 0: return None
    assert list(q.seed) == list(SEEDS), (method, variant, frac, list(q.seed))
    return dict(t=q.test_mse.values.astype(float), v=q.val_mse.values.astype(float), r=q.test_r.values.astype(float), df=q)

# Setting D recalibrated parent. Label-matched (primary): affine fitted on the training subset of that fraction and seed (d_recal_labelmatched.csv);
# validation-fitted (reference): affine fitted on all validation peaks (t11_affine_parent.csv; its validation MSE is in-sample).
Z4 = {s: np.load(f"{xp.EXP}/data/processed/parentMPP_ctx4k_s{s}.npz") for s in SEEDS}
def recal_cells():
    out = {}
    for f in (0.01, 0.1, 1.0):
        lt, lv, vt, vv = [], [], [], []
        for s in SEEDS:
            a = LMF[(LMF.which == "ctx4k") & (LMF.seed == s) & np.isclose(LMF.frac, f)].iloc[0]
            lt.append(np.mean((a.intercept + a.slope * Z4[s]["te"] - H[TE]) ** 2)); lv.append(np.mean((a.intercept + a.slope * Z4[s]["va"] - H[VA]) ** 2))
            b = AFF[(AFF.which == "ctx4k") & (AFF.seed == s) & np.isclose(AFF.frac, f)].iloc[0]; assert b.fit_on == "val"
            vt.append(b.affine); vv.append(np.mean((b.intercept + b.slope * Z4[s]["va"] - H[VA]) ** 2))
            chk = np.mean((b.intercept + b.slope * Z4[s]["te"] - H[TE]) ** 2); assert abs(chk - b.affine) < 1e-9, (chk, b.affine)
        out[("LM", f)] = dict(t=np.array(lt), v=np.array(lv)); out[("VAL", f)] = dict(t=np.array(vt), v=np.array(vv))
    return out
RECAL = recal_cells()

SETTINGS = {"A": dict(df=T03, zs=T03, ridge=BL), "B": dict(df=B27, zs=B27, ridge=BL), "C": dict(df=DR, zs=DR, ridge=BL), "D": dict(df=CX, zs=CX, ridge=BL)}
def get(st, col, f):
    """cell for setting st, column col, fraction f (None if absent)."""
    S = SETTINGS[st]
    if col == "ridge": return cell(BL, "6-mer ridge", f)
    if col == "zs": return cell(S["zs"], "zero-shot parent", 0.0)
    if col == "scratch": return cell(T03, "(a) scratch, tuned", f) if st == "B" else cell(S["df"], "(a) scratch", f)
    if col == "scratch_plainB": return cell(B27, "(a) scratch", f) if st == "B" else None
    if col == "probe": return cell(S["df"], "linear probe", f)
    if col == "dres": return cell(S["df"], "(d) residual", f)
    if col == "ft": return cell(S["df"], "(b) fine-tune", f)
    if col == "recal": return RECAL.get(("LM", f)) if st == "D" else None
    raise KeyError(col)
# consistency of the two ridge sources
_rd = max(abs(cell(BL, "6-mer ridge", f)["t"] - cell(T03, "6-mer ridge", f)["t"]).max() for f in FRN)
trace(f"ridge test MSE t01_baselines vs t03_runs: max abs diff {_rd:.2e}")

# ------------------------------------------------------------------ macro registry
MACROS = []; _seen = set()
def add(name, val, src):
    assert re.fullmatch("[A-Za-z]+", name), name
    assert name not in _seen, name
    _seen.add(name); MACROS.append((name, val, src))
def fm(v, dec): return f"{v:.{dec}f}"
def sg(v, dec): return "\\ensuremath{" + f"{v:+.{dec}f}" + "}"
def ng(v, dec):   # unsigned number, minus sign in math mode if negative
    return fm(v, dec) if v >= 0 else "\\ensuremath{" + fm(v, dec) + "}"
def pct(v, dec): return f"{v * 100:.{dec}f}\\%"
def dec_for(v): return 4 if abs(v) < 0.01 else 3

# ---------- dataset
Ys = d.Y
add("nPeaksTotal", f"{int(T04['exact_dup_seq']['n']):,}", "t04_checks.json exact_dup_seq.n")
add("nPeaksTrain", f"{len(TR):,}", "xp.D() split == train (final_project_exploration/data)")
add("nPeaksVal", f"{len(VA):,}", "xp.D() split == val (chr9, chr18)")
add("nPeaksTest", f"{len(TE):,}", "xp.D() split == test (chr1, chr8, chr21)")
assert len(TR) + len(VA) + len(TE) == T04["exact_dup_seq"]["n"]
add("nCellTypes", str(Ys.shape[1]), "xp.D() Y columns (HSC + 12 others)")
dt = T04["donor_table"]
add("nHSCSamples", str(sum(v["HSC"] for v in dt.values())), "t04_checks.json donor_table")
add("nMPPSamples", str(sum(v["MPP"] for v in dt.values())), "t04_checks.json donor_table")
add("nDonors", str(len(dt)), "t04_checks.json donor_table")
om = BL[BL.method.str.startswith("observed MPP")].iloc[0]
add("mseObsMPPasHSC", fm(om.test_mse, 3), "t01_baselines.csv row 'observed MPP (oracle...)' test_mse")
add("rObsMPPasHSC", fm(om.test_r, 3), "t01_baselines.csv row 'observed MPP (oracle...)' test_r")
tm = cell(BL, "train mean", 1.0)
add("mseTrainMean", fm(tm["t"].mean(), 3), "t01_baselines.csv 'train mean' frac 1.0 test_mse, mean of 3 seeds")

# ---------- mean test / validation MSE of every method, setting and fraction
NAME = {"ridge": "Ridge", "zs": "ZS", "scratch": "Scratch", "probe": "Probe", "dres": "Dres", "ft": "Ft", "recal": "RecalLM"}
SRC = {"A": "t03_runs.csv", "B": "t09_base27.csv", "C": "t09_dres1k.csv", "D": "t09_ctx4k.csv"}
for st in "ABCD":
    for col in ("ridge", "zs", "scratch", "scratch_plainB", "probe", "dres", "ft", "recal"):
        nm = {"scratch_plainB": "ScratchLrB"}.get(col, NAME.get(col))
        if col == "scratch" and st == "B": nm = "ScratchTuned"
        for f in ((0.0,) if col == "zs" else tuple(FRN)):
            c = get(st, col, f)
            if c is None: continue
            suf = "" if col == "zs" else FRN[f]
            src = {"ridge": "t01_baselines.csv '6-mer ridge'", "recal": "d_recal_labelmatched.csv + parentMPP_ctx4k npz (test MSE of label-matched affine parent)",
                   "scratch_plainB": "t09_base27.csv '(a) scratch' (lr 2.7e-3, untuned per fraction)"}.get(col, SRC[st] + (" '(a) scratch, tuned'" if (col == "scratch" and st == "B") else ""))
            for kind, v in (("mse", c["t"].mean()), ("sd", sd1(c["t"]) if len(c["t"]) > 1 else float("nan"))):
                add(f"{kind}{nm}{st}{suf}", fm(v, 3), src + f" test_mse, {kind} over n=3 seeds (frac {f:g})")
            add(f"msev{nm}{st}{suf}", fm(c["v"].mean(), 3), src + f" validation MSE at selected epoch, mean over n=3 (biased low for trained models) (frac {f:g})")
            if "r" in c: add(f"r{nm}{st}{suf}", fm(c["r"].mean(), 3), src + f" test_r mean over n=3 (frac {f:g})")
# the validation-fitted recalibrated parent (reference, D)
for f in (0.01, 0.1, 1.0):
    c = RECAL[("VAL", f)]
    add(f"mseRecalValD{FRN[f]}", fm(c["t"].mean(), 3), "t11_affine_parent.csv ctx4k 'affine' (affine fitted on validation peaks), mean over n=3")

# ---------- paired comparisons (g5_bootstrap_v2.csv) and their validation mirror (g6_val_mirror_v2.csv)
COMP = {"linear probe - zero-shot parent": "ProbeZS", "(d) residual - zero-shot parent": "DresZS", "(b) fine-tune - zero-shot parent": "FtZS",
        "zero-shot parent - (a) scratch": "ZSScratch", "zero-shot parent - (a) scratch, tuned": "ZSScratchTuned", "zero-shot parent - 6-mer ridge": "ZSRidge",
        "(a) scratch - 6-mer ridge": "ScratchRidge", "(a) scratch, tuned - 6-mer ridge": "ScratchTunedRidge",
        "(b) fine-tune - (d) residual": "FtDres",
        "(d) residual - recalibrated parent": "DresRecalVal", "(b) fine-tune - recalibrated parent": "FtRecalVal",
        "(d) residual - recalibrated parent (label-matched)": "DresRecalLM", "(b) fine-tune - recalibrated parent (label-matched)": "FtRecalLM"}
G = G5.merge(G6[["setting", "frac", "comparison", "mean_diff_val", "sd_val", "seed_rule_val", "agree", "seed_signs_val"]], on=["setting", "frac", "comparison"], how="left", validate="one_to_one")
assert len(G) == len(G5) == 137 and G.agree.notna().all()
FAMILIES = []   # (stem-with-setting-frac, row description)
for i, g in G.iterrows():
    if g.comparison not in COMP: continue
    stem = COMP[g.comparison]
    base = f"gap{stem}{g.setting}{FRN[g.frac]}"
    dc = dec_for(g.mean_diff); row = f"g5_bootstrap_v2.csv row {i + 2} ({g.setting}, frac {g.frac:g}, '{g.comparison}'; first minus second)"
    add(base, sg(g.mean_diff, dc), row + " mean_diff")
    add(base + "Lo", sg(g.si_lo, dc), row + " si_lo (95% seed-inclusive interval)")
    add(base + "Hi", sg(g.si_hi, dc), row + " si_hi")
    add(base + "Sd", fm(g.sd_diff, 4 if g.sd_diff < 0.01 else 3), row + " sd_diff (sd of the 3 paired seed differences)")
    add(base + "Label", g.label, row + " label")
    add(base + "Signs", g.seed_signs.replace("neg", "negative").replace("pos", "positive"), row + " seed_signs")
    add(base + "Val", sg(g.mean_diff_val, dec_for(g.mean_diff_val)), f"g6_val_mirror_v2.csv same row, mean_diff_val")
    add(base + "ValRule", "real" if g.seed_rule_val == "real" else "noise", "g6_val_mirror_v2.csv seed_rule_val")
    add(base + "Agree", "yes" if bool(g.agree) else "no", "g6_val_mirror_v2.csv agree (seed rule on validation equals seed rule on test)")
    claim = "yes" if (g.label in ("real", "no measurable difference") and bool(g.agree)) else "no"
    add(base + "Claim", claim, "label in {real, no measurable difference} and g6 agree (a claim needs validation to agree with test); 'no' = not claimable")
assert sum(1 for g in G.itertuples() if g.comparison in COMP) == 137
# counts of comparisons and labels
add("nCompTotal", str(len(G)), "g5_bootstrap_v2.csv rows")
for st in "ABCD": add(f"nComp{st}", str((G.setting == st).sum()), f"g5_bootstrap_v2.csv rows of setting {st}")
add("nAgreeVal", str(int(G.agree.sum())), "g6_val_mirror_v2.csv agree == True")
# GMP comparisons: the CMP -> GMP replication (g13_results.csv) and its labelled recalibration rows (g13r_recal.csv, agree set)
_g13 = pd.read_csv(f"{RES}/g13_results.csv"); _g13r = pd.read_csv(f"{RES}/g13r_recal.csv"); _g13r = _g13r[_g13r.agree.notna()]
_ngmp = len(_g13) + len(_g13r); _agmp = int(_g13.agree.astype(bool).sum()) + int(_g13r.agree.astype(bool).sum())
add("nCompGMP", str(_ngmp), "g13_results.csv rows + g13r_recal.csv rows with an agree flag")
add("nAgreeGMP", str(_agmp), "agree == True in those rows")
add("nCompAll", str(len(G) + _ngmp), "nCompTotal + nCompGMP (all labelled test comparisons)")
add("nPeaksOnePct", f"{max(1, int(len(TR) * 0.01)):,}", "train.py subset size max(1, int(n_train * frac)) at frac 0.01")
add("nValRealTestNoise", str(int(((G.seed_rule_val == "real") & (G.seed_rule != "real")).sum())), "g6_val_mirror_v2.csv seed_rule_val real, seed_rule_test not real")
add("nValNoiseTestReal", str(int(((G.seed_rule_val != "real") & (G.seed_rule == "real")).sum())), "g6_val_mirror_v2.csv seed_rule_val not real, seed_rule_test real")
add("nLabelReal", str(int((G.label == "real").sum())), "g5_bootstrap_v2.csv label == real")
add("nLabelNMD", str(int((G.label == "no measurable difference").sum())), "g5_bootstrap_v2.csv label == no measurable difference")
add("nLabelInconclusive", str(int((G.label == "inconclusive").sum())), "g5_bootstrap_v2.csv label == inconclusive")
# extra check, not one of the 137 comparisons: the adapted models against the ridge at 100% (g5b_adapted_vs_ridge.py)
GR = csv("g5b_adapted_vs_ridge.csv")
RSTEM = {"linear probe - 6-mer ridge": "ProbeRidge", "(d) residual - 6-mer ridge": "DresRidge", "(b) fine-tune - 6-mer ridge": "FtRidge"}
for i, g in GR.iterrows():
    base = f"gap{RSTEM[g.comparison]}{g.setting}{FRN[g.frac]}"; dc = dec_for(g.mean_diff)
    row = f"g5b_adapted_vs_ridge.csv row {i + 2} ({g.setting}, frac {g.frac:g}, '{g.comparison}'; first minus second)"
    add(base, sg(g.mean_diff, dc), row + " mean_diff")
    add(base + "Lo", sg(g.si_lo, dc), row + " si_lo (95% seed-inclusive interval)")
    add(base + "Hi", sg(g.si_hi, dc), row + " si_hi")
    add(base + "Label", g.label, row + " label")
    add(base + "Agree", "yes" if bool(g.agree) else "no", row + " agree (seed rule on validation equals seed rule on test)")
add("nAdaptRidgeReal", str(int((GR.label == "real").sum())), "g5b_adapted_vs_ridge.csv label == real")
add("nAdaptRidge", str(len(GR)), "g5b_adapted_vs_ridge.csv rows")
tcrit = 2 * math.sqrt(3.0)
add("seedRulePval", fm(2 * (1 - stats.t.cdf(tcrit, 2)), 3), "two-sided t-test p for |mean| = 2 sd, n = 3 (df 2): 2*(1 - t_cdf(2*sqrt(3), 2))")
adapt = G[G.comparison.isin(["linear probe - zero-shot parent", "(d) residual - zero-shot parent", "(b) fine-tune - zero-shot parent"]) & G.setting.isin(list("ABC"))].sd_diff.values * 3
scr = G[G.comparison == "zero-shot parent - (a) scratch"].sd_diff.values * 3
for nm, arr, desc in (("Adapt", adapt, "adaptation-vs-ZS rows of A-C (33 rows)"), ("Scratch", scr, "ZS - scratch rows, untuned scratch, A-D (16 rows)")):
    for q, qn in ((0, "Min"), (10, "Ten"), (50, "Med"), (90, "Ninety"), (100, "Max")):
        add(f"pow{nm}{qn}", fm(np.percentile(arr, q), 3), f"3 x sd_diff percentile {q} over {desc}, g5_bootstrap_v2.csv")

# ---------- calibration control: recalibrate parent and scratch on validation
for st in "AC":
    for f in (0.01, 0.1):
        r = C1[(C1.kind == "closed") & (C1.setting == st) & np.isclose(C1.frac, f)].iloc[0]; mrow = C1[(C1.kind == "mean") & (C1.setting == st) & np.isclose(C1.frac, f)].iloc[0]
        src = f"c1_calibration.csv ({st}, frac {f:g})"
        add(f"calClosed{st}{FRN[f]}", fm(r.closed_of_mean_gap, 3), src + " closed_of_mean_gap")
        add(f"calClosedPct{st}{FRN[f]}", pct(r.closed_of_mean_gap, 0), src + " closed_of_mean_gap x 100")
        add(f"calGapBefore{st}{FRN[f]}", sg(mrow.gap_before, 3), src + " gap_before (parent - scratch, test MSE, mean n=3)")
        add(f"calGapAfter{st}{FRN[f]}", sg(mrow.gap_after, 3), src + " gap_after (after recalibrating both on validation)")
# ---------- epoch selection of the adapted runs
for st in "ABCD":
    q = C2[(C2.setting == st) & (C2.method == "(b) fine-tune")]
    add(f"epFirst{st}", str(int(q.n_best_ep0.sum())), f"c2_epoch_selection.csv '(b) fine-tune' setting {st}, sum n_best_ep0")
    add(f"epRuns{st}", str(int(q.n_runs.sum())), f"c2_epoch_selection.csv '(b) fine-tune' setting {st}, sum n_runs")
qa = C2[C2.setting == "A"]
add("epRParentMinA", fm(qa.r_vs_parent_min.min(), 4), "c2_epoch_selection.csv setting A (all methods) min r_vs_parent_min")
add("epRParentMaxA", fm(qa.r_vs_parent_max.max(), 5), "c2_epoch_selection.csv setting A (all methods) max r_vs_parent_max")
qd = C2[(C2.setting == "D") & (C2.method == "(b) fine-tune")]
add("epMedBestDMin", f"{qd.median_best_ep.min():g}", "c2_epoch_selection.csv setting D '(b) fine-tune' median_best_ep min over fractions")
add("epMedBestDMax", f"{qd.median_best_ep.max():g}", "c2_epoch_selection.csv setting D '(b) fine-tune' median_best_ep max over fractions")
# ---------- slopes of the recalibrated parent
a_lm = LMF.slope.values; a_val = AFF[AFF.which == "ctx4k"].slope.values
add("slopeLMMin", fm(a_lm.min(), 2), "d_recal_labelmatched.csv slope min (9 rows)")
add("slopeLMMax", fm(a_lm.max(), 2), "d_recal_labelmatched.csv slope max")
add("slopeValCtxMin", fm(a_val.min(), 2), "t11_affine_parent.csv which=ctx4k slope min (validation-fitted)")
add("slopeValCtxMax", fm(a_val.max(), 2), "t11_affine_parent.csv which=ctx4k slope max")
a_vd = AFF[AFF.which == "dres1k"].slope.values
add("slopeValDresMin", fm(a_vd.min(), 2), "t11_affine_parent.csv which=dres1k slope min (validation-fitted, Setting C)")
add("slopeValDresMax", fm(a_vd.max(), 2), "t11_affine_parent.csv which=dres1k slope max")
# ---------- parent identity (Setting A): every parent output as a zero-shot HSC predictor
Z = BL[BL.method.str.startswith("zero-shot head")].copy(); Z["ct"] = Z.method.str.replace("zero-shot head: ", "")
CTN = {"MPP": "MPP", "CMP": "CMP", "LMPP": "LMPP", "GMP": "GMP", "MEP": "MEP", "CLP": "CLP", "B": "B", "Mono": "Mono", "CD4+ T cell": "CDfour", "CD8+ T cell": "CDeight", "NK": "NK", "Ery": "Ery"}
for ct, nm in CTN.items():
    zz = Z[Z.ct == ct].sort_values("seed"); assert len(zz) == 3
    add(f"mseHead{nm}", fm(zz.test_mse.mean(), 3), f"t01_baselines.csv 'zero-shot head: {ct}' test_mse mean n=3")
    add(f"sdHead{nm}", fm(sd1(zz.test_mse), 3), f"t01_baselines.csv 'zero-shot head: {ct}' test_mse sd n=3")
    add(f"rObsHead{nm}", fm(zz.r_obs_ct_vs_hsc.iloc[0], 3), f"t01_baselines.csv 'zero-shot head: {ct}' r_obs_ct_vs_hsc (observed r with HSC on TEST peaks)")
rtr = {ct: xp.r(d.Y[ct].values[TR], H[TR]) for ct in CTN}   # observed r(cell type, HSC) on TRAIN peaks (figure 2 abscissa)
for ct, nm in CTN.items(): add(f"rObsTrainHead{nm}", fm(rtr[ct], 3), f"Pearson r of observed '{ct}' vs HSC log(1+CPM) on the {len(TR):,} train peaks (xp.D())")
for f in (0.01, 1.0):
    c = cell(T03, "(d) residual", f, "pMono"); assert c is not None
    add(f"mseDresMonoParent{FRN[f]}", fm(c["t"].mean(), 3), f"t03_runs.csv '(d) residual' variant pMono frac {f:g} test_mse mean n=3")
zt = cell(T03, "MPP-only parent, zero-shot", 0.0, "tMPP"); za = cell(T03, "zero-shot parent", 0.0)
dd_ = zt["t"] - za["t"]
add("mseMPPOnlyParentA", fm(zt["t"].mean(), 3), "t03_runs.csv 'MPP-only parent, zero-shot' tMPP test_mse mean n=3")
add("gapMPPOnlyParentA", sg(dd_.mean(), 3), "t03_runs.csv tMPP minus zero-shot parent, paired by seed, mean")
add("gapMPPOnlyParentASd", fm(sd1(dd_), 3), "t03_runs.csv tMPP minus zero-shot parent, paired by seed, sd")
# ---------- HSC-specific signal, reliability, untrained networks
dv = T04["delta_var"]
add("varDeltaHSCMPP", fm(dv["var"], 4), "t04_checks.json delta_var.var")
add("fracDeltaOfHSCVar", pct(dv["frac_of_hsc_var"], 2), "t04_checks.json delta_var.frac_of_hsc_var")
add("varHSCTest", fm(T04["level"]["var_hsc_test"], 3), "t04_checks.json level.var_hsc_test")
add("varDeltaReproducible", fm(dv["reproducible_var"], 4), "t04_checks.json delta_var.reproducible_var")
add("hscReliability", fm(T04["level"]["reliability"], 3), "t04_checks.json level.reliability (split-half, Spearman-Brown)")
add("hscSplitHalfR", fm(T04["level"]["split_half_r"], 3), "t04_checks.json level.split_half_r")
add("mseObsMPPasHSCCheck", fm(dv["mse_obsMPP_as_HSC"], 3), "t04_checks.json delta_var.mse_obsMPP_as_HSC")
ut = T04["untrained_hsc_head_r_vs_hsc_test"]
add("untrainedHeadRMin", ng(min(ut), 2), "t04_checks.json untrained_hsc_head_r_vs_hsc_test min")
add("untrainedHeadRMax", ng(max(ut), 2), "t04_checks.json untrained_hsc_head_r_vs_hsc_test max")
# test r of trained models at 100% labels (ranges by group)
rr = {}
for st in "ABCD":
    for col in ("scratch", "ft", "dres", "probe"):
        c = get(st, col, 1.0)
        if c is not None: rr[(st, col)] = c["r"]
for nm, keys in (("A", [("A", k) for k in ("scratch", "ft", "dres", "probe")]), ("AScratch", [("A", "scratch")]), ("All", list(rr))):
    arr = np.concatenate([rr[k] for k in keys])
    add(f"rTrained{nm}Min", fm(arr.min(), 3), "test_r at 100% labels, all seeds, " + ("Setting A scratch/(b)/(d)/probe" if nm == "A" else "Setting A plain scratch" if nm == "AScratch" else "scratch/(b)/(d)/probe in A-D") + " (t03_runs.csv, t09_*.csv)")
    add(f"rTrained{nm}Max", fm(arr.max(), 3), "same set, max")
# ---------- controls and explored choices
def pair(df, m1, v1, m2, v2, f):
    a, b = cell(df, m1, f, v1), cell(df, m2, f, v2)
    return a["t"] - b["t"], a["v"] - b["v"]
for f in (0.01, 0.1):
    dt_, dv_ = pair(T03, "(a) scratch", "ms", "(a) scratch", "", f)
    add(f"stepsGapTest{FRN[f]}", sg(dt_.mean(), 3), f"t03_runs.csv '(a) scratch' variant ms minus default, frac {f:g}, test MSE, paired by seed, mean n=3")
    add(f"stepsGapTest{FRN[f]}Sd", fm(sd1(dt_), 3), "same, sd")
    add(f"stepsGapVal{FRN[f]}", sg(dv_.mean(), 3), "same, validation MSE (selected epoch), mean")
for f in (0.01, 1.0):
    dt_, dv_ = pair(T03, "(d) residual", "fbn", "(d) residual", "", f)
    add(f"fbnGapTest{FRN[f]}", sg(dt_.mean(), 4), f"t03_runs.csv '(d) residual' variant fbn minus default, frac {f:g}, test, mean n=3")
    add(f"fbnGapTest{FRN[f]}Sd", fm(sd1(dt_), 4), "same, sd")
    add(f"fbnGapVal{FRN[f]}", sg(dv_.mean(), 4), "same, validation")
# LR screen: seed 0, validation MSE (ms variant is the default-lr run of the same step budget at 1%)
lrv = {}
for mth in ("(b) fine-tune", "(d) residual"):
    for f in (0.01, 1.0):
        base = "ms" if f == 0.01 else ""
        vals = {nm: float(T03[(T03.method == mth) & (T03.variant == var) & np.isclose(T03.frac, f) & (T03.seed == 0)].val_mse.iloc[0]) for nm, var in (("lo", "lrlo"), ("def", base), ("hi", "lrhi"))}
        lrv[(mth, f)] = vals
        k = ("Ft" if mth.startswith("(b)") else "Dres") + FRN[f]
        add(f"lrGapLo{k}", sg(vals["lo"] - vals["def"], 4), f"t03_runs.csv {mth} seed 0 frac {f:g}: val(lr 1e-4) - val(lr 3e-4, variant '{base}')")
        add(f"lrGapHi{k}", sg(vals["hi"] - vals["def"], 4), f"t03_runs.csv {mth} seed 0 frac {f:g}: val(lr 9e-4) - val(lr 3e-4)")
mx = max(abs(v["lo"] - v["def"]) for v in lrv.values()); mx2 = max(abs(v["hi"] - v["def"]) for v in lrv.values())
add("lrGapMaxAbsTransfer", fm(max(mx, mx2), 4), "max over (b),(d) x {1%,100%} x {lr 1e-4, 9e-4} of |val difference to lr 3e-4|, seed 0")
add("lrGapMaxAbsDres", fm(max(max(abs(v["lo"] - v["def"]), abs(v["hi"] - v["def"])) for k, v in lrv.items() if k[0].startswith("(d)")), 4), "same restricted to (d)")
add("lrGapMaxAbsFtHundred", fm(max(abs(lrv[("(b) fine-tune", 1.0)]["lo"] - lrv[("(b) fine-tune", 1.0)]["def"]), abs(lrv[("(b) fine-tune", 1.0)]["hi"] - lrv[("(b) fine-tune", 1.0)]["def"])), 4), "same restricted to (b) at 100%")
for f in (0.01, 0.1, 1.0):
    a, b = cell(T03, "(a) scratch", f, "lr27"), cell(T03, "(a) scratch", f, "")
    add(f"lrScratchNineValGap{FRN[f]}", sg((a["v"] - b["v"]).mean(), 3), f"t03_runs.csv '(a) scratch' lr27 (2.7e-3 = 9x) minus default, frac {f:g}, validation, mean n=3")
    add(f"lrScratchNineTestGap{FRN[f]}", sg((a["t"] - b["t"]).mean(), 3), f"same, test MSE ")
for f in FRN:
    a, b = cell(T03, "(a) scratch, tuned", f), cell(T03, "(a) scratch", f, "")
    add(f"tunedScratchValGap{FRN[f]}", sg((a["v"] - b["v"]).mean(), 3), f"t03_runs.csv '(a) scratch, tuned' minus default scratch, frac {f:g}, validation MSE, mean n=3 (picked variants: " + ",".join(sorted({str(x) for x in a["df"].picked.unique()})) + ")")
a, b = cell(T03, "(a) scratch", 1.0, "lr27"), cell(T03, "(a) scratch", 1.0, "")
add("scratchHundredDefaultTest", fm(b["t"].mean(), 3), "t03_runs.csv '(a) scratch' frac 1.0 default test mean n=3")
add("scratchHundredNineTest", fm(a["t"].mean(), 3), "t03_runs.csv '(a) scratch' lr27 frac 1.0 test mean n=3")
# donor hold-out (A, 100%; 6 splits; test)
def dpair(c1, c2):
    x = (DON[c1] - DON[c2]).values; return x.mean(), sd1(x), int((np.sign(x) == np.sign(x.mean())).sum())
for nm, c1, c2 in (("DresZS", "(d) residual", "zero-shot parent"), ("FtZS", "(b) fine-tune", "zero-shot parent"), ("ZSRidge", "zero-shot parent", "6-mer ridge")):
    m, s, k = dpair(c1, c2)
    add(f"donor{nm}", sg(m, 3), f"t03_donor.csv ({c1}) - ({c2}), mean over n=6 splits (one seed each; not independent)")
    add(f"donor{nm}Sd", fm(s, 3), "same, sd over the 6 splits")
    add(f"donor{nm}Same", f"{k}/6", "same, splits with the sign of the mean")
# shuffled-label control
mshuf = json.load(open("runs/G4_sanity_shuffled_f1.0_s0_r2/scratch_f1.0_s0/metrics.json"))
add("shuffleTestR", fm(mshuf["test"]["hsc_pearson"], 3), "runs/G4_sanity_shuffled_f1.0_s0_r2/scratch_f1.0_s0/metrics.json test.hsc_pearson")
comp = open("results/g4_untrained_composition.txt").read()
ur = [float(x) for x in re.findall(r"seed \d: val r=\S+ test r=(\S+) ", comp)]; assert len(ur) == 8
add("untrainedNetRMin", ng(min(ur), 2), "results/g4_untrained_composition.txt (log, 8 random-init nets) test r min")
add("untrainedNetRMax", ng(max(ur), 2), "same, max")
gcr = re.search(r"GC\+GC\^2\+CpG fit on train, eval te: r=(\S+) ", comp)
add("compositionLinearR", fm(float(gcr.group(1)), 3), "composition.log 'GC+GC^2+CpG fit on train, eval te' r")
# reproduction: regenerated result files vs the originals, and three retrained runs
ra = open("results/g4_ra_comparison.txt").read()
mm = re.search(r"non-ridge\s*:\s*(\d+) groups, max\|diff\| = (\S+)", ra); rm = re.search(r"ridge-related\s*:\s*(\d+) groups, max\|diff\| = (\S+)", ra)
def sci(v):
    m, e = f"{v:.1e}".split("e"); return "\\ensuremath{" + m + "\\times 10^{" + str(int(e)) + "}}"
add("reproMaxNonRidge", sci(float(mm.group(2))), "results/g4_ra_comparison.txt (log) non-ridge max|diff|")
add("reproMaxRidge", sci(float(rm.group(2))), "same log, ridge-related max|diff|")
RC = [("RcScratchHundred", "runs/G4_Rc_scratch_f1.0_s0/scratch_f1.0_s0", T03, "(a) scratch", 1.0),
      ("RcScratchOne", "runs/G4_Rc_scratch_f0.01_s0_r2/scratch_f0.01_s0", T03, "(a) scratch", 0.01),
      ("RcDresOne", "runs/G4_Rc_residual_f0.01_s0_r3/residual_f0.01_s0", T03, "(d) residual", 0.01)]
for nm, path, df_, mth, f in RC:
    mnew = json.load(open(path + "/metrics.json")); orig = df_[(df_.method == mth) & (df_.variant == "") & np.isclose(df_.frac, f) & (df_.seed == 0)].iloc[0]
    add(f"repro{nm}Test", sg(mnew["test"]["hsc_mse"] - orig.test_mse, 4), f"{path}/metrics.json test.hsc_mse minus t03_runs.csv test_mse (seed 0, frac {f:g})")
    add(f"repro{nm}Orig", fm(orig.test_mse, 4), "t03_runs.csv test_mse original")
    add(f"repro{nm}New", fm(mnew["test"]["hsc_mse"], 4), f"{path}/metrics.json test.hsc_mse")
# test-use counts
tuc = open("results/test_use_counts.md").read().splitlines()
for key, nm in (("| P1 ", "One"), ("| P2 ", "Two"), ("| P3 ", "Three"), ("| P4 ", "Four")):
    ln = [l for l in tuc if l.startswith(key)][0]; cellv = ln.split("|")[2]
    add(f"testRuns{nm}", re.search(r"\d+", cellv).group(0), f"results/test_use_counts.md table row '{key.strip('| ').strip()}' column 2")
import glob as _glob   # final-week training runs (replication, smoke and check runs) that wrote test metrics
_wk = [p for p in sorted(_glob.glob("runs/**/metrics.json", recursive=True)) if "test" in json.load(open(p))]
add("testRunsFive", str(len(_wk)), "runs/**/metrics.json that contain test metrics")

# ------------------------------------------------------------------ Table 1 and the validation mirror
def fcell(c, key, ndec=3, star=""):
    if c is None: return "--"
    x = c[key]; m = x.mean(); s = sd1(x) if len(x) > 1 else 0.0
    t = f"{m:.{ndec}f}" if (s == 0 or not np.isfinite(s) or s < 5e-10) else f"{m:.{ndec}f}$\\,\\pm\\,${s:.{ndec}f}"
    return t + star
def make_table(key, fname, comment):
    cols = [("ridge", "6-mer ridge"), ("scratch", "scratch"), ("zs", "zero-shot"), ("probe", "probe"), ("dres", "(d)"), ("ft", "(b)"), ("recal", "recal.")]
    L = ["% " + c for c in comment]
    L.append("\\resizebox{\\linewidth}{!}{%"); L.append("\\begin{tabular}{@{}cc" + "c" * len(cols) + "@{}}"); L.append("\\toprule")
    L.append("Setting & HSC labels & " + " & ".join(n for _, n in cols) + " \\\\"); L.append("\\midrule")
    for si, st in enumerate("ABCD"):
        for fi, f in enumerate((0.01, 0.1, 1.0)):
            row = [st if fi == 0 else "", FRP[f]]
            for col, _ in cols:
                c = get(st, col, 0.0 if col == "zs" else f)
                star = ""
                if col == "scratch" and st == "B": star = "$^{\\dagger}$"
                if col == "recal" and f == 1.0 and c is not None: star = "$^{\\ddagger}$"
                row.append(fcell(c, key, 3, star))
            L.append(" & ".join(row) + " \\\\")
        if si < 3: L.append("\\addlinespace")
    L.append("\\bottomrule"); L.append("\\end{tabular}%"); L.append("}")
    open(f"{GEN}/{fname}", "w").write("\n".join(L) + "\n")
make_table("t", "table1.tex", [
    "Table 1 body. Generated by scripts/make_report_assets.py; do not edit by hand.",
    "Test MSE on log(1+CPM) of HSC (chr1, chr8, chr21), mean +- sd over n = 3 seeds (sd of 3 values, ddof 1); the 6-mer ridge at 100% is one deterministic fit (identical across seeds), shown without sd.",
    "Columns: ridge = 6-mer ridge (penalty chosen on validation); scratch = CNN trained from scratch (A, C, D: plain recipe of that setting; B: tuned scratch, marked with a dagger:",
    "  per-fraction best cell of the lr x step-budget grid by mean validation MSE); zero-shot = MPP head of the parent pretrained without HSC labels; probe = linear probe; (d) = frozen parent + residual CNN;",
    "  (b) = fine-tuning; recal. = Setting D only, 2-parameter recalibrated parent fitted on the training subset of that fraction (label-matched); the 100% value (double dagger) is fitted on the 10% subset (approximation).",
    "Setting D has no probe run. 4 kb rows (D): EMA on at 100% only.",
    "Inputs: results/t03_runs.csv (A), t09_base27.csv (B), t09_dres1k.csv (C), t09_ctx4k.csv (D), t01_baselines.csv (ridge), d_recal_labelmatched.csv (+ parentMPP_ctx4k npz)."])
make_table("v", "table_valmirror.tex", [
    "Validation mirror of Table 1 (appendix). Generated by make_report_assets.py; do not edit by hand.",
    "Validation MSE (chr9, chr18) at the SELECTED EPOCH, mean +- sd over n = 3 seeds. BIAS: for every trained model (scratch, probe, (d), (b)) the epoch was selected on this very set, so the numbers are biased LOW;",
    "  the tuned scratch of Setting B is additionally the best lr x budget cell by mean validation MSE. Unbiased: zero-shot parent and 6-mer ridge (the ridge penalty is chosen on validation, so mildly biased).",
    "  The label-matched recalibrated parent (D) is fitted on training peaks, so its validation MSE is out of sample. Same layout and markers as table1.tex.",
    "Inputs: same files as table1.tex (val_mse columns; recal. validation MSE recomputed from the parent's validation predictions in parentMPP_ctx4k_s*.npz)."])

# ------------------------------------------------------------------ Table 2 (explored choices, validation only)
_mj = {}
def mj(path):
    if path not in _mj: _mj[path] = json.load(open(path + "/metrics.json"))
    return _mj[path]
def valsel(m):
    """validation HSC MSE at the selected epoch (minimal val_sel; fallback val_hsc_mse) - the rule of t03_summary.py / t09_replication.py."""
    log = m["log"]; k = "val_sel" if all("val_sel" in e for e in log) else "val_hsc_mse"
    return float(min(log, key=lambda e: e[k])["val_hsc_mse"])
TR_CHECK = []
def runs_from_csv(df, method, variant, frac):
    q = df[(df.method == method) & (df.variant == variant) & np.isclose(df.frac, frac)].sort_values("seed"); out = []
    for _, r in q.iterrows():
        v = valsel(mj(xp.res(r.run))); TR_CHECK.append(abs(v - r.val_mse)); out.append(v)
    assert len(out) in (3, 1), (method, variant, frac, len(out)); return np.array(out)
def runs_seed0(df, method, variant, frac):
    q = df[(df.method == method) & (df.variant == variant) & np.isclose(df.frac, frac) & (df.seed == 0)]; assert len(q) == 1
    v = valsel(mj(xp.res(q.iloc[0].run))); TR_CHECK.append(abs(v - q.iloc[0].val_mse)); return np.array([v])
def direct(path): return np.array([valsel(mj(path))])
def directs(paths): return np.array([valsel(mj(p)) for p in paths])
MS = xp.MS1 + "/runs"
def dbg(norm):
    j = json.load(open(f"{xp.EXP}/data/processed/debug_train_hsc_{norm}.json")); assert j["args"]["target"] == "hsc" and j["args"]["arch"] == "base"
    return np.array([min(e["val"]["mse"] for e in j["log"])]), j["args"]["epochs"]
ROWS2 = []   # (group, label, {frac: array}, note)
def R(group, label, cells, n=None): ROWS2.append((group, label, cells, n))
GR_SCR = "Scratch base CNN, budget and learning rate (3 seeds)"
R(GR_SCR, "lr 3e-4, $\\leq$12 epochs (default)", {f: runs_from_csv(T03, "(a) scratch", "", f) for f in (0.01, 0.1, 1.0)})
R(GR_SCR, "lr 3e-4, more steps ($\\leq$400 / 40 epochs)", {f: runs_from_csv(T03, "(a) scratch", "ms", f) for f in (0.01, 0.1)})
R(GR_SCR, "lr 9e-4", {f: runs_from_csv(T03, "(a) scratch", "lr9", f) for f in (0.01, 0.1, 1.0)})
R(GR_SCR, "lr 9e-4, more steps", {f: runs_from_csv(T03, "(a) scratch", "lr9ms", f) for f in (0.01, 0.1)})
R(GR_SCR, "lr 2.7e-3", {f: runs_from_csv(T03, "(a) scratch", "lr27", f) for f in (0.01, 0.1, 1.0)})
R(GR_SCR, "lr 2.7e-3, more steps", {f: runs_from_csv(T03, "(a) scratch", "lr27ms", f) for f in (0.01, 0.1)})
GR_LR = "Transfer learning rate, base lr (seed 0 only)"
for mth, nm in (("(b) fine-tune", "(b)"), ("(d) residual", "(d)")):
    R(GR_LR, f"{nm}, lr 1e-4", {f: runs_seed0(T03, mth, "lrlo", f) for f in (0.01, 1.0)})
    R(GR_LR, f"{nm}, lr 3e-4 (default)", {0.01: runs_seed0(T03, mth, "ms", 0.01), 1.0: runs_seed0(T03, mth, "", 1.0)})
    R(GR_LR, f"{nm}, lr 9e-4", {f: runs_seed0(T03, mth, "lrhi", f) for f in (0.01, 1.0)})
GR_BN = "(d) frozen-BatchNorm control (3 seeds)"
R(GR_BN, "BN statistics updated (default)", {f: runs_from_csv(T03, "(d) residual", "", f) for f in (0.01, 1.0)})
R(GR_BN, "BN statistics frozen", {f: runs_from_csv(T03, "(d) residual", "fbn", f) for f in (0.01, 1.0)})
GR_ARCH = "Architecture and regularisation, scratch, 100\\% labels (seed 0)"
for lab, rn in (("base, no EMA (control)", "scratch_f1.0_s0"), ("base + EMA", "scratch_f1.0_s0_base_ema"), ("base + EMA + wd 0.05", "scratch_f1.0_s0_base_ema_wd"),
                ("flat + EMA", "scratch_f1.0_s0_flat_ema"), ("dres + EMA", "scratch_f1.0_s0_dres_ema"), ("dres + EMA + wd 0.05", "scratch_f1.0_s0_dres_ema_wd"),
                ("dres + EMA + wd 0.05 + shift 50 bp", "scratch_f1.0_s0_dres_shift"), ("dres + EMA + wd 0.05 + dropout 0.4", "scratch_f1.0_s0_dres_drop"),
                ("dres + EMA + wd 0.1 + dropout 0.4 + shift 50 bp", "scratch_f1.0_s0_dres_reg")):
    R(GR_ARCH, lab, {1.0: direct(f"{MS}/{rn}")})
GR_CTX = "Input context, dres + EMA + wd 0.05, scratch, 100\\% labels"
R(GR_CTX, "1 kb (seed 0)", {1.0: direct(f"{MS}/scratch_f1.0_s0_dres_ema_wd")})
R(GR_CTX, "2 kb (seed 0)", {1.0: direct(f"{MS}/scratch_f1.0_s0_dres_ctx2k")})
R(GR_CTX, "4 kb (seed 0)", {1.0: direct(f"{MS}/scratch_f1.0_s0_dres_ctx4k")})
R(GR_CTX, "2 kb (3 seeds)", {1.0: directs([f"{MS}/scratch_f1.0_s{s}_dres_ctx2k" for s in SEEDS])})
R(GR_CTX, "4 kb (3 seeds)", {1.0: directs([f"{MS}/scratch_f1.0_s{s}_dres_ctx4k" for s in SEEDS])})
GR_NORM = "Normalisation, base CNN, 100\\% labels (seed 0)"
for nm, lab in (("bn", "BatchNorm"), ("ln", "LayerNorm"), ("gn", "GroupNorm")):
    v, ep = dbg(nm); R(GR_NORM, f"{lab} ($\\leq${ep} epochs)", {1.0: v})
trace(f"table 2: {len(TR_CHECK)} csv-derived runs re-read from metrics.json; max |val(metrics.json) - val_mse(csv)| = {max(TR_CHECK):.2e}")
def t2cell(a):
    if a is None: return "--"
    return f"{a.mean():.3f}" if len(a) == 1 else f"{a.mean():.3f}$\\,\\pm\\,${sd1(a):.3f}"
def nseeds(cells): ns = {len(a) for a in cells.values()}; assert len(ns) == 1; return ns.pop()
L = ["% Table 2 body: explored choices, VALIDATION MSE at the selected epoch (chr9, chr18), mean +- sd over n seeds; rows with n = 1 are single-seed (marked with a dagger).",
     "% Generated by scripts/make_report_assets.py from metrics.json of the runs named in results/t03_runs.csv (columns 'run') and the milestone ablation run folders",
     "%   $MS1_ROOT/runs/scratch_f1.0_s*_{base_ema,...,dres_ctx4k}; normalisation rows: $EXP_ROOT/data/processed/debug_train_hsc_{bn,ln,gn}.json (min validation MSE over epochs).",
     "% Validation MSE at the selected epoch is biased low for trained models (the epoch is selected on it); compare rows only as differences between settings.",
     "% Learning-rate / step-budget rows: lr in the row label is the base lr of the run; transfer rows use lr/10 (b) and lr/3 (d). Default row at 1% for (b),(d) is the 400-epoch run (variant ms) so all three lr cells share a step budget.",
     "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{@{}lccccc@{}}", "\\toprule", "Choice & 1\\% & 10\\% & 100\\% & seeds \\\\", "\\midrule"]
last = None
for gi, (grp, lab, cells, n) in enumerate(ROWS2):
    if grp != last:
        if last is not None: L.append("\\midrule")
        L.append("\\multicolumn{5}{@{}l}{\\emph{" + grp + "}} \\\\"); last = grp
    ns = nseeds(cells)
    L.append(" & ".join(["\\quad " + lab] + [t2cell(cells.get(f)) for f in (0.01, 0.1, 1.0)] + [str(ns) + ("$^{\\dagger}$" if ns == 1 else "")]) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}%", "}"]
open(f"{GEN}/table2_explored.tex", "w").write("\n".join(L) + "\n")
# macros for the explored-choice rows: context 3-seed rows and the best architecture row
for lab, key in (("2 kb (3 seeds)", "ContextTwoKb"), ("4 kb (3 seeds)", "ContextFourKb"), ("dres + EMA + wd 0.05", "ArchDresEmaWd"), ("base, no EMA (control)", "ArchBaseControl"),
                 ("1 kb (seed 0)", "ContextOneKbS"), ("2 kb (seed 0)", "ContextTwoKbS"), ("4 kb (seed 0)", "ContextFourKbS")):
    r_ = [x for x in ROWS2 if x[1] == lab][0][2][1.0]
    add(f"vmse{key}", fm(r_.mean(), 3), f"Table 2 row '{lab}' validation MSE (metrics.json), mean over n={len(r_)}")
for nm, lab in (("BN", "BatchNorm"), ("LN", "LayerNorm"), ("GN", "GroupNorm")):
    r_ = [x for x in ROWS2 if x[1].startswith(lab)][0][2][1.0]
    add(f"vmseNorm{nm}", fm(r_.mean(), 3), f"debug_train_hsc_{nm.lower()}.json min validation MSE over epochs (seed 0)")

# ------------------------------------------------------------------ write macros.tex and the index
def write_macros():
    hdr = ["% Result macros. Generated by scripts/make_report_assets.py; do not edit by hand.",
           "% Inputs: see the header of the script and macros_index.md (macro -> value -> source).",
           "% Signed numbers are wrapped in \\ensuremath so they print with a true minus sign in text."]
    body = [f"\\newcommand{{\\{n}}}{{{v}}}" for n, v, s in MACROS]
    open(f"{GEN}/macros.tex", "w").write("\n".join(hdr + body) + "\n")
    I = ["# Macro index (generated; macro -> value -> source)", "", f"{len(MACROS)} macros. Values are the LaTeX bodies as printed. Per-comparison macros (gap...) come in groups: stem, +Lo, +Hi, +Sd, +Label, +Signs, +Val, +ValRule, +Agree, +Claim;",
         "see the family list at the end. Name pattern: gap<Comparison><Setting A-D><Fraction One|Three|Ten|Thirty|Hundred>.", "",
         "| macro | value | source |", "|---|---|---|"]
    for n, v, s in MACROS:
        if re.search(r"(Lo|Hi|Sd|Label|Signs|Val|ValRule|Agree|Claim)$", n) and n.startswith("gap") and not n.startswith("gapMPP"): continue
        I.append(f"| \\{n} | `{v}` | {s} |")
    I += ["", "## Comparison families (suffixes +Lo +Hi +Sd +Label +Signs +Val +ValRule +Agree +Claim exist for each stem below)", "", "| stem | comparison (first minus second) | settings x fractions present |", "|---|---|---|"]
    for comp, stem in COMP.items():
        q = G[G.comparison == comp]; I.append(f"| gap{stem}<S><Frac> | {comp} | " + ", ".join(f"{r.setting}:{r.frac:g}" for r in q.itertuples()) + " |")
    I += ["", "## Headline numbers per setting/fraction (full list above): mse<Method><S><Frac> (test MSE mean), sd<Method><S><Frac>, msev<Method><S><Frac> (validation, mean), r<Method><S><Frac> (test r mean). Methods: Ridge, ZS (no fraction), Scratch (B: ScratchTuned; ScratchLrB = untuned lr 2.7e-3), Probe, Dres, Ft, RecalLM (D)."]
    open(f"{GEN}/macros_index.md", "w").write("\n".join(I) + "\n")
# ---------- error bins of HSC - MPP (GC-corrected) and accessibility; model minus scratch at 100% (Figure 3)
EBIN = {"A": csv("t07_error_bins.csv"), "C": csv("t07_error_bins_dres1k.csv")}
EBMOD = {"ZS": "zero-shot parent", "Dres": "(d) residual 100%", "Ft": "(b) fine-tune 100%", "Ridge": "6-mer ridge 100%"}
def ebpiv(st, bn): return EBIN[st][EBIN[st].bin_by == bn].pivot_table(index=["bin", "seed"], columns="model", values="mse")
for st in "AC":
    w = ebpiv(st, "HSC - MPP (GC-corrected)"); bb = EBIN[st][EBIN[st].bin_by == "HSC - MPP (GC-corrected)"]
    for bnum, bn_ in ((5, "Top"), (1, "Bottom")):
        for k, mname in EBMOD.items():
            dd = (w[mname] - w["(a) scratch 100%"]).xs(bnum, level=0).values; assert len(dd) == 3
            add(f"eb{bn_}{k}Gap{st}", sg(dd.mean(), 3), f"t07_error_bins{'' if st == 'A' else '_dres1k'}.csv, bin_by HSC - MPP, bin {bnum}: mse({mname}) - mse((a) scratch 100%), paired by seed, mean n=3")
            add(f"eb{bn_}{k}Gap{st}Sd", fm(sd1(dd), 3), "same, sd over 3 seeds")
        for k, mname in {**EBMOD, "Scratch": "(a) scratch 100%"}.items():
            if k == "Ridge": continue
            bv = bb[(bb.bin == bnum) & (bb.model == mname)].bias.values
            add(f"eb{bn_}Bias{k}{st}", sg(bv.mean(), 3), f"same file, bias (prediction - observed) of '{mname}' in bin {bnum}, mean over 3 seeds")
        add(f"eb{bn_}MeanY{st}", fm(bb[(bb.bin == bnum) & (bb.model == "zero-shot parent")].mean_y.mean(), 2), f"same file, mean observed HSC in bin {bnum}, mean over 3 seeds")
        add(f"eb{bn_}Mse{st}Scratch", fm(w["(a) scratch 100%"].xs(bnum, level=0).mean(), 3), f"same file, test MSE of '(a) scratch 100%' in bin {bnum}")
write_macros()

# ------------------------------------------------------------------ figures
OI = dict(blue="#0072B2", orange="#E69F00", green="#009E73", verm="#D55E00", pink="#CC79A7", sky="#56B4E9", black="#000000", grey="#666666")
plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "font.family": "DejaVu Sans", "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.5, "legend.frameon": False})
STY = {"ridge": (OI["verm"], "s", "6-mer ridge"), "scratch": (OI["blue"], "o", "scratch CNN (A, C: plain; B: tuned)"), "probe": (OI["pink"], "v", "linear probe"),
       "dres": (OI["orange"], "D", "(d) frozen parent + residual CNN"), "ft": (OI["green"], "^", "(b) fine-tuned parent")}
OFFS = {"ridge": -0.06, "scratch": -0.03, "probe": 0.0, "dres": 0.03, "ft": 0.06}
# Figure 1: one row of three panels (Settings A-C) with the legend below.
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.35), sharey=True); flat = list(axs)
for ax, st in zip(flat[:3], "ABC"):
    zc = get(st, "zs", 0.0); m, s = zc["t"].mean(), sd1(zc["t"])
    ax.axhspan(m - s, m + s, color=OI["grey"], alpha=0.18, lw=0); ax.axhline(m, color=OI["black"], lw=1.1, ls="--", zorder=2)
    for col, (clr, mk, lab) in STY.items():
        pts = [(f, get(st, col, f)) for f in FRN if get(st, col, f) is not None]
        xs = np.array([100 * f * 10 ** OFFS[col] for f, _ in pts]); ms = np.array([c["t"].mean() for _, c in pts]); es = np.array([sd1(c["t"]) if len(c["t"]) > 1 else 0.0 for _, c in pts])
        es = np.where(es < 5e-10, 0.0, es)
        ax.errorbar(xs, ms, yerr=es, color=clr, marker=mk, ms=3.6, lw=1.1, capsize=1.6, elinewidth=0.7, mec="white", mew=0.4, zorder=3)
    ax.set_xscale("log"); ax.set_xticks([1, 3, 10, 30, 100]); ax.set_xticklabels(["1", "3", "10", "30", "100"]); ax.minorticks_off(); ax.set_ylim(0.598, 0.738); ax.set_xlim(0.8, 125)
    ax.text(0.04, 0.95, st, transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")
flat[0].set_ylabel("Test MSE (log(1+CPM))"); flat[1].set_xlabel("HSC-labelled training peaks (% of 125,578)")
for ax in flat[1:]: ax.tick_params(labelleft=False)
hs = []
from matplotlib.lines import Line2D
hs.append(Line2D([], [], color=OI["black"], ls="--", lw=1.1, label="zero-shot parent (mean $\\pm$ sd)"))
for col, (clr, mk, lab) in STY.items(): hs.append(Line2D([], [], color=clr, marker=mk, ms=4, lw=1.1, mec="white", mew=0.4, label=lab))
fig.legend(handles=hs, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 0.0), columnspacing=1.6)
fig.tight_layout(pad=0.6, w_pad=0.8, rect=(0, 0.185, 1, 1))
fig.savefig(f"{FIG}/fig1_learning_curve.pdf", metadata={"CreationDate": None, "Creator": None, "Producer": None})
plt.close(fig)

# fig 2: zero-shot test MSE of each head vs observed correlation with HSC on TRAIN peaks (Setting A)
trace("fig2 observed r(cell type, HSC) on train peaks: " + ", ".join(f"{k} {v:.3f}" for k, v in rtr.items()))
fig, ax = plt.subplots(figsize=(4.4, 3.2))
xs = []; ys = []; es = []; labs = []
for ct in CTN:
    zz = Z[Z.ct == ct].test_mse; xs.append(rtr[ct]); ys.append(zz.mean()); es.append(sd1(zz)); labs.append(ct)
ax.errorbar(xs, ys, yerr=es, fmt="o", color=OI["blue"], ms=4.2, mec="white", mew=0.5, capsize=1.6, elinewidth=0.7, zorder=3)
OFF2 = {"MPP": (-3, 6), "LMPP": (5, 6), "CMP": (-6, -12), "GMP": (-9, 7), "MEP": (5, 1), "CLP": (5, 1), "B": (-9, -10), "Mono": (5, -8), "CD4+ T cell": (-30, 5), "CD8+ T cell": (-40, 2), "NK": (5, 1), "Ery": (5, 1)}
for ct, x, y in zip(labs, xs, ys):
    ax.annotate(ct.replace("+ T cell", "").replace("CD4", "CD4 T").replace("CD8", "CD8 T") if ct.startswith("CD") else ct, (x, y), xytext=OFF2.get(ct, (4, 3)), textcoords="offset points", fontsize=6.5)
ax.set_xlabel("Observed r of the cell type with HSC (train peaks)"); ax.set_ylabel("Zero-shot test MSE on HSC (log(1+CPM))")
ax.set_xlim(0.30, 1.02); fig.tight_layout(pad=0.6)
fig.savefig(f"{FIG}/fig2_parent_identity.pdf", metadata={"CreationDate": None, "Creator": None, "Producer": None})
plt.close(fig)

# fig 3 (appendix): error by bin, model minus scratch CNN at 100% labels; rows = bin variable, columns = setting A / C
fig, axs = plt.subplots(2, 2, figsize=(5.6, 4.1), sharey="row")
EBSTY = {"ZS": (OI["black"], "o", "--", "zero-shot parent"), "Ft": (OI["green"], "^", "-", "(b) fine-tuned, 100%"), "Dres": (OI["orange"], "D", "-", "(d) residual, 100%"), "Ridge": (OI["verm"], "s", "-", "6-mer ridge, 100%")}
for ri, (bn, xl) in enumerate((("HSC - MPP (GC-corrected)", "HSC $-$ MPP quintile (5 = more open in HSC)"), ("accessibility (mean of other 12 types)", "Accessibility quintile (other 12 cell types)"))):
    for ci, st in enumerate("AC"):
        ax = axs[ri, ci]; w = ebpiv(st, bn)
        for i, (k, (clr, mk, ls, lab)) in enumerate(EBSTY.items()):
            dd = (w[EBMOD[k]] - w["(a) scratch 100%"]).groupby(level=0).agg(["mean", "std"])
            ax.errorbar(dd.index.values + 0.07 * (i - 1.5), dd["mean"], yerr=dd["std"], color=clr, marker=mk, ls=ls, ms=3.4, lw=1.0, capsize=1.5, elinewidth=0.6, mec="white", mew=0.4, zorder=3)
        ax.axhline(0, color="#222222", lw=0.7); ax.set_xticks(range(1, 6))
        ax.set_xlabel(xl)
        if ci == 0: ax.set_ylabel("MSE minus scratch (100%)")
        ax.text(0.04, 0.95, st, transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")
hs = [Line2D([], [], color=c, marker=m, ls=l, ms=3.6, lw=1.0, mec="white", mew=0.4, label=lab) for k, (c, m, l, lab) in EBSTY.items()]
fig.legend(handles=hs, loc="lower center", ncol=4, fontsize=6.6, bbox_to_anchor=(0.5, -0.01), handlelength=1.8, columnspacing=1.0)
fig.tight_layout(pad=0.6, w_pad=0.8, h_pad=0.8, rect=(0, 0.05, 1, 1))
fig.savefig(f"{FIG}/fig3_error_bins.pdf", metadata={"CreationDate": None, "Creator": None, "Producer": None})
plt.close(fig)

# ------------------------------------------------------------------ trace file
trace(f"macros: {len(MACROS)}")
trace(f"table 2 rows: {len(ROWS2)}")
open(f"{RES}/assets_trace.txt", "w").write("\n".join(TRACE) + "\n")
print("macros", len(MACROS)); print("\n".join(TRACE))
