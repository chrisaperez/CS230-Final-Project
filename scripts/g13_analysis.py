"""CMP -> GMP replication analysis (report Section 5.2 and Appendix A.7): the pre-registered hypotheses H1 and H2, in one run.

Child = GMP, parent head = CMP (default); metric keys inside the run folders are still named hsc_* (= the child).
Inputs (project-relative):
  --batch DIR   batch folder of the replication runs (default runs/G13_batch_r2). Runs are found by walking DIR for metrics.json and reading
                args (mode, frac, seed, child, parent, drop_ct) and log; test predictions come from test_preds.npy of each run. Pretrains P_s = multitask runs with args.drop_ct == child.
  $EXP_ROOT/data (peak table via xp.D(), seq_idx_uint8.npy, processed/feat_k6_c500.npy for the 6-mer ridge)
Computed (all on CPU, 3 threads, deterministic):
  per run: validation MSE at the selected epoch (rule of t03_summary.py: minimal val_sel, fallback val_hsc_mse), test MSE and r from test_preds.npy (scratch, probe, (d), (b) x 1/10/100% x seeds 0-2);
  zero-shot parent head of P_s (CPU inference of P_s/model.pt on the validation and test peaks, column = parent) on the child; 6-mer ridge on the child (same subsets as train.py/t01_baselines.py,
  penalty on validation MSE, float64 Gram as in xp.py); observed parent labels as a child predictor; train-mean; r(parent, child) observed on TRAIN peaks.
  paired comparisons (seed s of a transfer method uses pretrain s; zero-shot of seed s): H1 = probe/(d)/(b) minus zero-shot at 1/10/100% (9 cells); H2 = zero-shot minus scratch at 1%;
  extra (not pre-registered, labelled so): zero-shot minus scratch at 10/100%, zero-shot minus ridge at 1/10/100%.
  Statistics reuse g5_bootstrap.py: seed rule (3/3 same sign, |mean| > 2 sd), 1 Mb block bootstrap over test peaks (2000 resamples, RandomState(0), seed-averaged per-peak squared-error differences),
  seed-inclusive 95% interval and the label from that interval; validation mirror = seed rule on validation MSE at the selected epoch (no per-peak validation predictions of the runs exist),
  agree = seed rule on validation equals seed rule on test with the same sign (g6_val_mirror.py v2).
Decisions (g13_decisions.txt), with the H1 rule as changed before any GMP number was computed (the pre-registered block-CI rule is kept as a sensitivity result):
  H1 PRIMARY test decision: the seed-inclusive 95% interval inside [-0.01, +0.01] for all 9 cells gives supported; any cell entirely outside gives negative; else inconclusive.
     Band mirror (primary): supported stands only if all 9 validation mean differences (selected-epoch validation MSE) lie inside [-0.01, +0.01]; negative stands only if every test-outside cell has its
     validation mean beyond the same edge and validation seed rule real; otherwise inconclusive. Final H1 = (seed-inclusive interval, band mirror).
     Sensitivity grid {seed-inclusive, block bootstrap CI (pre-registered rule)} x {band, seedrule (supported needs the seed-rule label agreement in all 9 cells; negative: agree and validation seed rule real in the
     outside cells), strict (supported needs |val mean| + t_{0.975,2} sd_val / sqrt(3) <= 0.01 in all 9 cells; negative as band)}.
  H2: test decision = label of ZS - scratch at 1% (seed-inclusive interval): real and mean < 0 supported, real and mean > 0 negative, else inconclusive; validation mirror: the claim stands only if
     the validation seed rule is real with the same sign (agree); "beats" only if the final H2 is supported and |mean| >= 0.04.
--train_r_only: print r(parent, child) of the observed labels on TRAIN peaks and exit before any run file or validation/test label is used.
Overwrite guard (batch mode): refuses to run if any output file already exists. Batch mode also asserts the recipe (arch base, ctx 1000, no shuffle, no max_train) of every run and that every transfer run
used the pretrain of its own seed.
Outputs in --out_dir: g13_runs.csv (per run), g13_baselines.csv, g13_results.csv (comparisons), g13_decisions.txt, g13_zs_preds_s{s}.npy;
  in --gen_dir: table3_replication.tex (tabular body only), macros_g13.tex, macros_g13_index.md.
HSC check mode (--source hsc; no GMP file is read): the same code on the setting-A HSC runs (runs named by results/t03_runs.csv, pretrains
  $MS1_ROOT/runs/multitask_f1.0_s{s}_noHSC, child HSC, parent MPP), compared with results/g5_bootstrap_v2.csv (g13_hsc_check.txt).
Run: PYTHONPATH=src:scripts python scripts/g13_analysis.py [--batch DIR] [--out_dir DIR] [--gen_dir DIR]"""
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[_k] = "3"
import sys, re, json, glob, argparse
sys.path[:0] = ["src", "scripts"]
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from scipy import stats
import xp
from data import CELL_TYPES
from models import ARCHS
from g5_bootstrap import seed_stats, seed_incl, label, NBOOT

ap = argparse.ArgumentParser()
ap.add_argument("--batch", default="runs/G13_batch_r2"); ap.add_argument("--source", default="batch", choices=["batch", "hsc"])
ap.add_argument("--child", default=None); ap.add_argument("--parent", default=None)
ap.add_argument("--out_dir", default="results"); ap.add_argument("--gen_dir", default="report/generated")
ap.add_argument("--res_dir", default="results", help="results folder holding t03_runs.csv, t01_baselines.csv, g5_bootstrap_v2.csv (HSC check mode only)")
ap.add_argument("--train_r_only", action="store_true"); ap.add_argument("--prefix", default=None, help="macro prefix (default gmp; hsc check mode: hsccheck)"); ap.add_argument("--no_ridge", action="store_true")
A = ap.parse_args(); torch.set_num_threads(3)
HSC = A.source == "hsc"; CH = A.child or ("HSC" if HSC else "GMP"); PA = A.parent or ("MPP" if HSC else "CMP"); PFX = A.prefix or ("hsccheck" if HSC else "gmp")
EXP, MS1 = os.environ.get("EXP_ROOT", "final_project_exploration"), os.environ.get("MS1_ROOT", "final_project_milestone1")
if A.train_r_only:   # reads the peak table only; uses train peaks only; no run file, no validation/test label is used
    from data import load_table
    _c, _Y, _split, _ = load_table(data_dir=f"{EXP}/data"); _m = _split == "train"
    print(f"r({PA}, {CH}) observed labels on TRAIN peaks (n = {int(_m.sum())}): {float(np.corrcoef(_Y[PA].values[_m], _Y[CH].values[_m])[0, 1]):.6f}"); sys.exit(0)
if A.source == "batch":   # overwrite guard, before any data is read
    _ex = [f for f in glob.glob(f"{A.out_dir}/g13_zs_preds_s*.npy") + [f"{A.out_dir}/{n}" for n in ("g13_runs.csv", "g13_baselines.csv", "g13_results.csv", "g13_decisions.txt")] +
           [f"{A.gen_dir}/{n}" for n in ("table3_replication.tex", "macros_g13.tex", "macros_g13_index.md")] if os.path.exists(f)]
    if _ex: raise SystemExit(f"refusing to overwrite existing replication outputs: {_ex}")
os.makedirs(A.out_dir, exist_ok=True); os.makedirs(A.gen_dir, exist_ok=True)
FR = (0.01, 0.1, 1.0); FRN = {0.01: "One", 0.1: "Ten", 1.0: "Hundred"}; FRP = {0.01: "1\\%", 0.1: "10\\%", 1.0: "100\\%"}; SEEDS = (0, 1, 2)
MODE = {"scratch": "scratch", "probe": "probe", "residual": "residual", "finetune": "finetune"}
NAME = {"scratch": "scratch", "probe": "probe", "residual": "(d)", "finetune": "(b)", "zs": "zero-shot", "ridge": "ridge"}
LOG = []
def say(s=""): LOG.append(s); print(s, flush=True)

# ------------------------------------------------------------------ data
d = xp.D(); tr, va, te = d.tr, d.va, d.te; Yc, Yp = d.Y[CH].values, d.Y[PA].values; yte, yva = Yc[te], Yc[va]
blk = pd.factorize(d.block[te])[0]; nb = blk.max() + 1; cnt = np.bincount(blk, minlength=nb)
I = np.random.RandomState(0).randint(0, nb, (NBOOT, nb)); den = cnt[I].sum(1)
def boot(diff):
    S = np.bincount(blk, weights=diff, minlength=nb); m = S[I].sum(1) / den; return diff.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), m.std(ddof=1)
def mse(p, y): return float(((np.asarray(p, float) - y) ** 2).mean())
def rr(p, y): return float(np.corrcoef(p, y)[0, 1])
def valsel(m):
    log = m["log"]; k = "val_sel" if all("val_sel" in e for e in log) else "val_hsc_mse"; e = min(log, key=lambda e: e[k]); return float(e["val_hsc_mse"]), int(e["epoch"])

# ------------------------------------------------------------------ run discovery
RUNS, PRE, RARGS = {}, {}, {}
if HSC:
    T03 = pd.read_csv(f"{A.res_dir}/t03_runs.csv"); T03["variant"] = T03["variant"].astype(object).where(T03["variant"].notna(), "")
    M3 = {"scratch": "(a) scratch", "probe": "linear probe", "residual": "(d) residual", "finetune": "(b) fine-tune"}
    for mode, mname in M3.items():
        for _, r in T03[(T03.method == mname) & (T03.variant == "") & T03.frac.isin(FR)].iterrows(): RUNS[(mode, float(r.frac), int(r.seed))] = xp.res(r.run)
    for s in SEEDS: PRE[s] = f"{MS1}/runs/multitask_f1.0_s{s}_noHSC"
else:
    for p in sorted(glob.glob(f"{A.batch}/**/metrics.json", recursive=True)):
        m = json.load(open(p)); a = m["args"]; dd = os.path.dirname(p)
        if a["mode"] == "multitask" and a.get("drop_ct") == CH:
            assert int(a["seed"]) not in PRE, ("duplicate pretrain", dd); PRE[int(a["seed"])] = dd
            assert a.get("arch") == "base" and int(a.get("ctx", 0)) == 1000, ("pretrain recipe", dd, a.get("arch"), a.get("ctx"))
        elif a["mode"] in MODE and a.get("child") == CH and a.get("parent") == PA and float(a["frac"]) in FR:
            k = (a["mode"], float(a["frac"]), int(a["seed"])); assert k not in RUNS, ("duplicate run", k, dd); RUNS[k] = dd; RARGS[k] = a
            assert a.get("arch") == "base" and int(a.get("ctx", 0)) == 1000 and not a.get("shuffle_labels") and not a.get("max_train"), ("run recipe", dd, a.get("arch"), a.get("ctx"), a.get("shuffle_labels"), a.get("max_train"))
    for k, a in RARGS.items():   # every transfer run must have started from the pretrain of its own seed
        if k[0] != "scratch":
            assert k[2] in PRE, ("no pretrain for seed", k)
            assert os.path.realpath(os.path.dirname(a["pretrained"])) == os.path.realpath(PRE[k[2]]), ("pretrain pairing", k, a["pretrained"], PRE[k[2]])
need = [(m, f, s) for m in MODE for f in FR for s in SEEDS]; miss = [k for k in need if k not in RUNS]
say(f"source {A.source}; child {CH}, parent {PA}; runs found {len(RUNS)} of 36, pretrains {sorted(PRE)}; missing: {miss if miss else 'none'}")

# ------------------------------------------------------------------ per-run table
ENT = {}   # (name, frac, seed) -> dict(val, test, pred(test), r)
rows = []
for (mode, f, s), dd in sorted(RUNS.items()):
    m = json.load(open(f"{dd}/metrics.json")); v, ep = valsel(m); p = np.load(f"{dd}/test_preds.npy").ravel(); assert p.shape == yte.shape, (dd, p.shape)
    t = mse(p, yte); tm = float(m["test"]["hsc_mse"])
    ENT[(mode, f, s)] = dict(val=v, test=t, pred=p)
    rows.append(dict(method=NAME[mode], frac=f, seed=s, val_mse=v, test_mse=t, test_r=rr(p, yte), best_ep=ep, last_ep=int(m["log"][-1]["epoch"]), test_mse_metrics_json=tm, abs_diff_json=abs(t - tm), run=dd))
# ------------------------------------------------------------------ zero-shot parent head
SEQ = np.load(f"{EXP}/data/processed/seq_idx_uint8.npy", mmap_mode="r"); pi = CELL_TYPES.index(PA); idx = np.concatenate([va, te])
for s in SEEDS:
    if s not in PRE: continue
    m = ARCHS["base"](len(CELL_TYPES)); m.load_state_dict(torch.load(f"{PRE[s]}/model.pt", map_location="cpu")); m.eval(); o = np.argsort(idx); out = []
    with torch.no_grad():
        for i in range(0, len(o), 1024):
            x = torch.from_numpy(np.asarray(SEQ[idx[o[i:i + 1024]]])).long(); out.append(m(F.one_hot(x, 5)[..., :4].permute(0, 2, 1).float())[:, pi].numpy())
    P = np.empty(len(idx)); P[o] = np.concatenate(out); np.save(f"{A.out_dir}/g13_zs_preds_s{s}.npy", P.astype(np.float32))
    pv, pt = P[:len(va)], P[len(va):]; ENT[("zs", 0.0, s)] = dict(val=mse(pv, yva), test=mse(pt, yte), pred=pt)
    rows.append(dict(method="zero-shot", frac=0.0, seed=s, val_mse=mse(pv, yva), test_mse=mse(pt, yte), test_r=rr(pt, yte), run=PRE[s]))
    say(f"zero-shot head {PA} of pretrain seed {s}: validation MSE {mse(pv, yva):.4f}")
# ------------------------------------------------------------------ baselines
BASE = []
mu = float(Yc[tr].mean()); BASE.append(dict(baseline="train mean", val_mse=mse(np.full(len(va), mu), yva), test_mse=mse(np.full(len(te), mu), yte), test_r=float("nan")))
BASE.append(dict(baseline=f"observed {PA} as {CH} predictor", val_mse=mse(Yp[va], yva), test_mse=mse(Yp[te], yte), test_r=rr(Yp[te], yte)))
r_tr = rr(Yp[tr], Yc[tr]); BASE.append(dict(baseline=f"r({PA}, {CH}) observed on TRAIN peaks", val_mse=float("nan"), test_mse=float("nan"), test_r=r_tr))
say(f"r({PA}, {CH}) observed on train peaks = {r_tr:.4f}")
if not A.no_ridge:
    K6 = np.load(f"{EXP}/data/processed/feat_k6_c500.npy", mmap_mode="r"); cache = {}
    for s in SEEDS:
        for f in FR:
            np.random.seed(s); sub = tr if f >= 1 else np.random.choice(tr, max(1, int(len(tr) * f)), replace=False)   # same call as train.py / t01_baselines.py
            key = (f, tuple(np.sort(sub)[:5]), len(sub))
            if f >= 1 and ("full",) in cache: ENT[("ridge", f, s)] = cache[("full",)]; continue
            Xs = np.asarray(K6[np.sort(sub)], np.float32); ys = Yc[np.sort(sub)]
            rp, al, sc = xp.ridge_select(Xs, ys, np.asarray(K6[va], np.float32), yva, alphas=(10, 100, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6), by="mse")
            pv = rp.predict(np.asarray(K6[va], np.float32), al[0])[:, 0]; pt = rp.predict(np.asarray(K6[te], np.float32), al[0])[:, 0]
            e = dict(val=mse(pv, yva), test=mse(pt, yte), pred=pt, alpha=al[0]); ENT[("ridge", f, s)] = e
            if f >= 1: cache[("full",)] = e
            say(f"ridge frac {f:g} seed {s}: alpha {al[0]:g}, validation MSE {e['val']:.4f}")
    for (nm, f, s), e in ENT.items():
        if nm == "ridge": rows.append(dict(method="6-mer ridge", frac=f, seed=s, val_mse=e["val"], test_mse=e["test"], test_r=rr(e["pred"], yte), alpha=e["alpha"]))
RUNT = pd.DataFrame(rows); RUNT.to_csv(f"{A.out_dir}/g13_runs.csv", index=False)
for nm in ("ridge",):
    for f in FR:
        q = RUNT[(RUNT.method == "6-mer ridge") & np.isclose(RUNT.frac, f)]
        if len(q): BASE.append(dict(baseline=f"6-mer ridge {f:g}", val_mse=q.val_mse.mean(), test_mse=q.test_mse.mean(), test_r=q.test_r.mean()))
pd.DataFrame(BASE).to_csv(f"{A.out_dir}/g13_baselines.csv", index=False)

# ------------------------------------------------------------------ comparisons
def cmp_row(a, b, f, tag):
    ka = [(a, 0.0 if a == "zs" else f, s) for s in SEEDS]; kb = [(b, 0.0 if b == "zs" else f, s) for s in SEEDS]
    if not all(k in ENT for k in ka + kb): return None
    dt = [ENT[x]["test"] - ENT[z]["test"] for x, z in zip(ka, kb)]; dv = [ENT[x]["val"] - ENT[z]["val"] for x, z in zip(ka, kb)]
    D = np.mean([(ENT[x]["pred"] - yte) ** 2 - (ENT[z]["pred"] - yte) ** 2 for x, z in zip(ka, kb)], 0)
    mp, lo, hi, seb = boot(D); n, mean, sd, signs, rule = seed_stats(dt); df, slo, shi = seed_incl(mean, sd, seb, n); nv, vmean, vsd, vsigns, vrule = seed_stats(dv)
    agree = (vrule == "real" and rule == "real" and np.sign(vmean) == np.sign(mean)) or (vrule != "real" and rule != "real")
    lab = label(rule, slo, shi)
    return dict(hypothesis=tag, frac=f, comparison=f"{NAME[a]} - {NAME[b]}", n_seeds=n, mean_diff=mean, sd_diff=sd, seed_signs=signs, seed_rule=rule, ci_lo=lo, ci_hi=hi, se_block=seb, df=df, si_lo=slo, si_hi=shi,
                label=lab, label_block_ci=label(rule, lo, hi), beats_ok=bool(abs(mean) >= 0.04 and lab == "real"), mean_diff_val=vmean, sd_val=vsd, seed_signs_val=vsigns, seed_rule_val=vrule, agree=bool(agree))
CR = []
for b in ("probe", "residual", "finetune"):
    for f in FR: CR.append(cmp_row(b, "zs", f, "H1"))
for f in FR: CR.append(cmp_row("zs", "scratch", f, "H2" if f == 0.01 else "extra"))
for f in FR: CR.append(cmp_row("zs", "ridge", f, "extra"))
CR = [c for c in CR if c is not None]; RES = pd.DataFrame(CR)
for c in ("mean_diff", "sd_diff", "ci_lo", "ci_hi", "se_block", "si_lo", "si_hi", "mean_diff_val", "sd_val"): RES[c] = RES[c].round(6)
RES["df"] = RES.df.round(3); RES.to_csv(f"{A.out_dir}/g13_results.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); say(RES.drop(columns=["se_block", "df", "sd_val"]).to_string())

# ------------------------------------------------------------------ decisions
BAND = 0.01; TQ = float(stats.t.ppf(0.975, 2))
H = RES[RES.hypothesis == "H1"].copy()
def status(lo, hi): return "inside" if (lo >= -BAND and hi <= BAND) else "outside" if (hi < -BAND or lo > BAND) else "straddles"
def test_dec(st): return "incomplete" if len(st) < 9 else ("supported" if all(x == "inside" for x in st) else "negative" if any(x == "outside" for x in st) else "inconclusive")
if len(H):
    H["st_si"] = [status(a, b) for a, b in zip(H.si_lo, H.si_hi)]; H["st_bl"] = [status(a, b) for a, b in zip(H.ci_lo, H.ci_hi)]
    H["val_in_band"] = H.mean_diff_val.abs() <= BAND; H["val_t_lo"] = H.mean_diff_val - TQ * H.sd_val / np.sqrt(3); H["val_t_hi"] = H.mean_diff_val + TQ * H.sd_val / np.sqrt(3)
    H["val_strict"] = H.mean_diff_val.abs() + TQ * H.sd_val / np.sqrt(3) <= BAND
def beyond_edge(x, hi_col):   # test-outside cell: validation mean beyond the same edge and validation seed rule real
    below = x[hi_col] < -BAND
    return bool((x.mean_diff_val < -BAND if below else x.mean_diff_val > BAND) and x.seed_rule_val == "real")
GRID = {}
for ik, stcol, hic in (("si", "st_si", "si_hi"), ("block", "st_bl", "ci_hi")):
    T = test_dec(H[stcol]) if len(H) else "incomplete"; GRID[(ik, "test")] = T
    for mk in ("band", "seedrule", "strict"):
        if T in ("incomplete", "inconclusive"): GRID[(ik, mk)] = T; continue
        out = H[H[stcol] == "outside"]
        if T == "supported": ok = {"band": H.val_in_band.all(), "seedrule": H.agree.all(), "strict": H.val_strict.all()}[mk]
        else: ok = (out.agree.all() and (out.seed_rule_val == "real").all()) if mk == "seedrule" else all(beyond_edge(x, hic) for _, x in out.iterrows())
        GRID[(ik, mk)] = T if bool(ok) else "inconclusive"
dec, dec_bl, final_h1 = GRID[("si", "test")], GRID[("block", "test")], GRID[("si", "band")]
h2 = RES[RES.hypothesis == "H2"]
if len(h2) == 1:
    r = h2.iloc[0]; t2 = "supported" if (r.label == "real" and r.mean_diff < 0) else "negative" if (r.label == "real" and r.mean_diff > 0) else "inconclusive"
    final_h2 = t2 if (t2 == "inconclusive" or (r.agree and r.seed_rule_val == "real")) else "inconclusive"; beats = bool(final_h2 == "supported" and r.beats_ok)
else: t2 = final_h2 = "incomplete"; beats = False; r = None
L = [f"Replication decisions (child {CH}, parent {PA}; source {A.source}; batch {A.batch if not HSC else 'setting-A HSC runs'}); rules: amended H1 rule", "",
     f"H1 FINAL (primary: seed-inclusive 95% interval inside [-{BAND}, +{BAND}] for all 9 cells, then the band mirror): {final_h1}",
     f"H1 primary test decision (seed-inclusive interval, before the mirror): {dec}",
     "", "H1 sensitivity grid (rows = interval used for the test decision, columns = validation mirror; entries are the final H1 outcome):",
     f"  {'interval':38s} {'test only':14s} {'band':14s} {'seedrule':14s} {'strict':14s}"]
for ik, nm in (("si", "seed-inclusive 95% interval (primary)"), ("block", "block-bootstrap 95% CI (pre-registered rule)")): L.append(f"  {nm:38s} " + " ".join(f"{GRID[(ik, c)]:14s}" for c in ("test", "band", "seedrule", "strict")))
L += ["", "H1 cells: test status under both intervals; validation mean in band; validation seed-only t-interval (mean +- t_0.975,2 sd/sqrt(3)):"]
for _, x in H.iterrows(): L.append(f"  {x.comparison:16s} {x.frac:5.2f} mean {x.mean_diff:+.4f} sd {x.sd_diff:.4f} | seed-incl [{x.si_lo:+.4f}, {x.si_hi:+.4f}] {x.st_si:9s} | block [{x.ci_lo:+.4f}, {x.ci_hi:+.4f}] {x.st_bl:9s} | val mean {x.mean_diff_val:+.4f} in band {'yes' if x.val_in_band else 'no':3s} val t-interval [{x.val_t_lo:+.4f}, {x.val_t_hi:+.4f}] seed rule val {x.seed_rule_val} agree {x.agree} label {x.label}")
L += ["", f"H2 test decision (label with the seed-inclusive interval, ZS - scratch at 1%): {t2}", f"H2 validation mirror: -> final H2 = {final_h2}; 'beats' wording allowed: {beats}"]
if r is not None: L.append(f"  mean {r.mean_diff:+.4f} sd {r.sd_diff:.4f} signs {r.seed_signs} seed-incl [{r.si_lo:+.4f}, {r.si_hi:+.4f}] block CI [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}] label {r.label} | val mean {r.mean_diff_val:+.4f} rule {r.seed_rule_val} agree {r.agree}")
bm = BASE[0]["test_mse"]; L += ["", f"train-mean test MSE {bm:.4f}; the +-{BAND} band is {BAND / bm * 100:.2f}% of it", f"r({PA}, {CH}) on train peaks {r_tr:.4f}"]
open(f"{A.out_dir}/g13_decisions.txt", "w").write("\n".join(L) + "\n"); say("\n".join(L))

# ------------------------------------------------------------------ macros + table 3
MAC = []
def add(n, v, src): assert re.fullmatch("[A-Za-z]+", n), n; assert n not in {x[0] for x in MAC}, n; MAC.append((n, v, src))
def fm(v, dc): return f"{v:.{dc}f}"
def sg(v, dc): return "\\ensuremath{" + f"{v:+.{dc}f}" + "}"
def dcf(v): return 4 if abs(v) < 0.01 else 3
CN = {"probe - zero-shot": "ProbeZS", "(d) - zero-shot": "DresZS", "(b) - zero-shot": "FtZS", "zero-shot - scratch": "ZSScratch", "zero-shot - ridge": "ZSRidge"}
for _, x in RES.iterrows():
    base = f"{PFX}Gap{CN[x.comparison]}{FRN[x.frac]}"; dc = dcf(x.mean_diff); src = f"g13_results.csv ({x.hypothesis}, {x.comparison}, frac {x.frac:g})"
    add(base, sg(x.mean_diff, dc), src + " mean_diff"); add(base + "Lo", sg(x.si_lo, dc), src + " si_lo (seed-inclusive 95% interval)"); add(base + "Hi", sg(x.si_hi, dc), src + " si_hi")
    add(base + "CILo", sg(x.ci_lo, dc), src + " ci_lo (block bootstrap)"); add(base + "CIHi", sg(x.ci_hi, dc), src + " ci_hi")
    add(base + "Sd", fm(x.sd_diff, 4 if x.sd_diff < 0.01 else 3), src + " sd_diff"); add(base + "Label", x.label, src + " label (seed-inclusive interval)")
    add(base + "Signs", x.seed_signs.replace("neg", "negative").replace("pos", "positive"), src + " seed_signs")
    add(base + "Val", sg(x.mean_diff_val, dcf(x.mean_diff_val)), src + " mean_diff_val"); add(base + "ValRule", "real" if x.seed_rule_val == "real" else "noise", src + " seed_rule_val")
    add(base + "Agree", "yes" if x.agree else "no", src + " agree (seed rule on validation equals seed rule on test)")
    add(base + "ValInBand", "yes" if abs(x.mean_diff_val) <= BAND else "no", src + " |mean_diff_val| <= 0.01")
add(f"{PFX}HOneTest", dec, "g13_decisions.txt H1 primary test decision (seed-inclusive interval)"); add(f"{PFX}HOneFinal", final_h1, "g13_decisions.txt H1 final (seed-inclusive + band mirror)")
add(f"{PFX}HOneBlock", dec_bl, "g13_decisions.txt H1 test decision with the block-bootstrap CI (pre-registered rule; sensitivity)"); add(f"{PFX}HOneBlockFinal", GRID[("block", "band")], "g13_decisions.txt H1 block CI + band mirror (sensitivity)")
add(f"{PFX}HOneSeedRuleMirror", GRID[("si", "seedrule")], "g13_decisions.txt H1 seed-inclusive + seed-rule mirror (sensitivity)"); add(f"{PFX}HOneStrictMirror", GRID[("si", "strict")], "g13_decisions.txt H1 seed-inclusive + strict mirror (sensitivity)")
add(f"{PFX}HTwoBeats", "yes" if beats else "no", "g13_decisions.txt H2 beats wording allowed (final H2 supported and |mean| >= 0.04)"); add(f"{PFX}HTwoTest", t2, "g13_decisions.txt H2 test decision"); add(f"{PFX}HTwoFinal", final_h2, "g13_decisions.txt H2 after validation mirror")
add(f"{PFX}RParentChildTrain", fm(r_tr, 3), f"observed r({PA}, {CH}) on train peaks"); add(f"{PFX}MseTrainMean", fm(BASE[0]["test_mse"], 3), "g13_baselines.csv train mean test MSE")
add(f"{PFX}MseObsParent", fm(BASE[1]["test_mse"], 3), f"g13_baselines.csv observed {PA} as {CH} predictor, test MSE"); add(f"{PFX}RObsParent", fm(BASE[1]["test_r"], 3), "same, test r")
for nm, key in (("ZS", "zs"), ("Ridge", "ridge")):
    for f in ((0.0,) if key == "zs" else FR):
        q = RUNT[(RUNT.method == NAME[key] if key == "zs" else RUNT.method == "6-mer ridge") & np.isclose(RUNT.frac, f)]
        if len(q): sfx = "" if key == "zs" else FRN[f]; add(f"{PFX}Mse{nm}{sfx}", fm(q.test_mse.mean(), 3), f"g13_runs.csv {nm} test MSE mean n={len(q)}"); add(f"{PFX}Sd{nm}{sfx}", fm(q.test_mse.std(ddof=1), 3) if len(q) > 1 else "--", "sd")
for mode in MODE:
    for f in FR:
        q = RUNT[(RUNT.method == NAME[mode]) & np.isclose(RUNT.frac, f)]
        if len(q): add(f"{PFX}Mse{ {'scratch': 'Scratch', 'probe': 'Probe', 'residual': 'Dres', 'finetune': 'Ft'}[mode] }{FRN[f]}", fm(q.test_mse.mean(), 3), f"g13_runs.csv test MSE mean n={len(q)}"); add(f"{PFX}Sd{ {'scratch': 'Scratch', 'probe': 'Probe', 'residual': 'Dres', 'finetune': 'Ft'}[mode] }{FRN[f]}", fm(q.test_mse.std(ddof=1), 3) if len(q) > 1 else "--", "sd")
open(f"{A.gen_dir}/macros_g13.tex", "w").write("\n".join(["% CMP -> GMP replication result macros. Generated by scripts/g13_analysis.py; do not edit by hand."] + [f"\\newcommand{{\\{n}}}{{{v}}}" for n, v, s in MAC]) + "\n")
open(f"{A.gen_dir}/macros_g13_index.md", "w").write("\n".join(["# CMP -> GMP replication macro index (generated)", "", f"{len(MAC)} macros", "", "| macro | value | source |", "|---|---|---|"] + [f"| \\{n} | `{v}` | {s} |" for n, v, s in MAC]) + "\n")
T = ["% Table 3 body (fresh pair " + f"{PA} -> {CH}" + "). Generated by scripts/g13_analysis.py; do not edit by hand.",
     "% Paired differences (first minus second) in test MSE, mean over n = 3 seeds; block CI = 95% 1 Mb block bootstrap over test peaks; seed-incl. interval = seed-inclusive 95% interval; Val. mean = mean validation-MSE difference at the selected epoch;",
     "% Val. seed rule agrees = seed rule on validation equals seed rule on test. NOTE: the H1 cells (first nine rows) use the band mirror of the H1 rule (validation mean inside [-0.01, +0.01]), not the seed-rule agreement; the last column is the validation check.",
     "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{@{}llccclcl@{}}", "\\toprule", "Comparison & Labelled peaks & Difference & Block CI & Seed-incl. interval & Label & Val.\\ mean & Val.\\ seed rule agrees \\\\", "\\midrule"]
for tag in ("H1", "scratch"):
    q = RES[RES.hypothesis == "H1"] if tag == "H1" else RES[RES.comparison == "zero-shot - scratch"].sort_values("frac")   # H2 = the 1% row; 10% and 100% rows are extra
    if len(q) == 0: continue
    for _, x in q.iterrows():
        dc = dcf(x.mean_diff); f_ = lambda v: f"{v:+.{dc}f}".replace("-", "$-$")
        T.append(f"{x.comparison} & {FRP[x.frac]} & {f_(x.mean_diff)} & [{f_(x.ci_lo)}, {f_(x.ci_hi)}] & [{f_(x.si_lo)}, {f_(x.si_hi)}] & {x.label} & {f_(x.mean_diff_val)} & {'yes' if x.agree else 'no'} \\\\")
    T.append("\\addlinespace")
T[-1:] = ["\\bottomrule", "\\end{tabular}%", "}"]
open(f"{A.gen_dir}/table3_replication.tex", "w").write("\n".join(T) + "\n")

# ------------------------------------------------------------------ HSC check mode: compare with the setting-A rows of g5_bootstrap_v2.csv
if HSC:
    G5 = pd.read_csv(f"{A.res_dir}/g5_bootstrap_v2.csv"); G5 = G5[G5.setting == "A"]
    MAPC = {"probe - zero-shot": "linear probe - zero-shot parent", "(d) - zero-shot": "(d) residual - zero-shot parent", "(b) - zero-shot": "(b) fine-tune - zero-shot parent",
            "zero-shot - scratch": "zero-shot parent - (a) scratch", "zero-shot - ridge": "zero-shot parent - 6-mer ridge"}
    C = ["Replication analysis in HSC check mode vs results/g5_bootstrap_v2.csv (setting A)", ""]; worst = {}
    for _, x in RES.iterrows():
        g = G5[(G5.comparison == MAPC[x.comparison]) & np.isclose(G5.frac, x.frac)]
        if len(g) != 1: C.append(f"NO g5 ROW for {x.comparison} {x.frac}"); continue
        g = g.iloc[0]; dif = {c: abs(x[c] - g[c]) for c in ("mean_diff", "sd_diff", "ci_lo", "ci_hi", "si_lo", "si_hi")}
        for c, v in dif.items(): worst[c] = max(worst.get(c, 0), v)
        C.append(f"{x.comparison:22s} {x.frac:5.2f} mean {x.mean_diff:+.4f} vs {g.mean_diff:+.4f} | block CI [{x.ci_lo:+.4f},{x.ci_hi:+.4f}] vs [{g.ci_lo:+.4f},{g.ci_hi:+.4f}] | seed-incl [{x.si_lo:+.4f},{x.si_hi:+.4f}] vs [{g.si_lo:+.4f},{g.si_hi:+.4f}] | label {x.label} vs {g.label} | max abs diff {max(dif.values()):.2e}")
        if x.label != g.label: C.append("   LABEL MISMATCH")
    C.append(""); C.append("max abs difference per column over all rows: " + ", ".join(f"{c} {v:.2e}" for c, v in worst.items()))
    t01 = pd.read_csv(f"{A.res_dir}/t01_baselines.csv"); t03 = T03
    zs = RUNT[RUNT.method == "zero-shot"]; ref = t03[(t03.method == "zero-shot parent") & (t03.frac == 0)].sort_values("seed")
    C.append("zero-shot test MSE (CPU inference) vs t03_runs.csv: " + ", ".join(f"s{int(r.seed)} {r.test_mse:.6f} vs {q.test_mse:.6f} (diff {abs(r.test_mse - q.test_mse):.1e})" for (_, r), (_, q) in zip(zs.sort_values('seed').iterrows(), ref.iterrows())))
    run_chk = RUNT[RUNT.method.isin(["scratch", "probe", "(d)", "(b)"])]
    C.append(f"per-run: max |test MSE from test_preds.npy - metrics.json| = {run_chk.abs_diff_json.max():.2e}; max |val MSE (selected epoch) - t03_runs.csv val_mse| = " +
             f"{max(abs(r.val_mse - t03[(t03.method == {'scratch': '(a) scratch', 'probe': 'linear probe', '(d)': '(d) residual', '(b)': '(b) fine-tune'}[r.method]) & (t03.variant == '') & np.isclose(t03.frac, r.frac) & (t03.seed == r.seed)].val_mse.iloc[0]) for _, r in run_chk.iterrows()):.2e}")
    rg = RUNT[RUNT.method == "6-mer ridge"]
    if len(rg): C.append("ridge test MSE vs t01_baselines.csv: max abs diff " + f"{max(abs(r.test_mse - t01[(t01.method == '6-mer ridge') & np.isclose(t01.frac, r.frac) & (t01.seed == r.seed)].test_mse.iloc[0]) for _, r in rg.iterrows()):.2e}")
    open(f"{A.out_dir}/g13_hsc_check.txt", "w").write("\n".join(C) + "\n"); print("\n".join(C))
