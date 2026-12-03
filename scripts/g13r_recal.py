"""Recalibration control for the CMP -> GMP replication (report Appendix A.8): the nine H1 cells (exploratory, added after the replication results;
cannot change the H1/H2 decisions).

Question: how much of "adapted - zero-shot CMP head" (test MSE on GMP) is matched by a 2-parameter affine recalibration of the zero-shot CMP head fitted on the same labelled GMP training peaks?
Inputs (project-relative):
  --batch DIR (default runs/G13_batch_r2): the 3 pretrains P_s (multitask --drop_ct GMP) and the 27 probe/(d)/(b) runs, discovered and recipe/pairing-asserted exactly as g13_analysis.py;
     per run: metrics.json (args, n_train, log -> validation MSE at the selected epoch, rule of g13_analysis.py valsel) and test_preds.npy; per pretrain: model.pt (CMP head column).
  $EXP_ROOT/data (peak table via xp.D(); processed/seq_idx_uint8.npy)
  results/g13_zs_preds_s{0,1,2}.npy and g13_results.csv (outputs of g13_analysis.py; --g13_dir)
  scripts/g5_bootstrap.py (seed_stats, seed_incl, label, NBOOT), xp.py, src/models.py, data.py
  .cache/recal_lm_cache/ctx4k_s{s}_f0.1.npy and results/d_recal_labelmatched.csv (--dcheck only)
Computed (CPU, 3 threads, deterministic; nothing is retrained):
  S_{s,f}: training subset drawn as train.py:43,74-75 (np.random.seed(s); np.random.choice(tr, max(1, int(len(tr) * f)), replace=False) for f < 1; all train peaks for f = 1); |S| == n_train of the
     probe/(d)/(b) runs at (s, f); 1% subset inside the 10% subset.
  z = zero-shot CMP-head prediction of P_s: ONE function (zs_predict: CPU, batch 1024, sorted-index reading as g13_analysis.py) for train, validation and test peaks; train-peak predictions are cached in
     .cache/g13r_cache/ztrain_<sha256 of model.pt>.npy; validation+test output asserted equal to g13_zs_preds_s{s}.npy (<= 1e-5).
  R_LM(s, f): float64 np.polyfit(z[S], y_GMP[S], 1) (training labels only; primary reference). R_VAL(s): the same fit on all validation peaks (secondary, descriptive, in sample).
  Primary (9 labelled rows, kind 'primary'): probe / (d) / (b) minus R_LM at 1/10/100%, paired by seed; statistics exactly as g13_analysis.py cmp_row (seed rule, 1 Mb block bootstrap over test peaks,
     2000 resamples, RandomState(0), seed-averaged per-peak squared-error differences, seed-inclusive interval, label, validation mirror with the g6-v2 agree flag).
     'reading' applies the pre-specified reading mechanically (which bullet applies); 'g13_real_cell' flags the four cells labelled real in g13_results.csv.
  Descriptive only (no label, no decision): kind 'desc_vs_rval' (probe/(d)/(b) - R_VAL: mean, sd, seed signs), 'desc_rlm_zs' (R_LM - zero-shot per fraction), 'decomp' (for all 9 cells
     mean(adapted - zero-shot) = mean(R_LM - zero-shot) + mean(adapted - R_LM); the sum is asserted equal to the H1 mean_diff, <= 1e-6; no ratio or percentage).
Correctness checks: (a) subset sizes/nesting, (b) zero-shot match, (c) R_VAL slopes round to 0.81/0.88/0.98, (d) R_LM train MSE on S <= identity's, (e) --negtest, (f) two runs byte-identical (outside the
  script), (g) --identity_check, optional --dcheck.
Modes (exactly one; default = full):
  --fit_only        no-test mode: subsets, zero-shot match, fits, validation MSEs; no test label enters any computation (test MSE column left empty). Needs --out_dir (not results/).
  --identity_check  R_LM and R_VAL replaced by a = 0, b = 1; must reproduce the nine H1 rows of g13_results.csv (labels, seed signs, agree flags exactly; numeric columns <= 1e-6); writes all full-mode outputs to
                    --out_dir/--gen_dir (scratch folders required) plus identity_check.txt.
  --negtest         pairs R_LM of seed (s+1)%3 with run s; the pairing assert must fire before anything is written (no test metric is computed).
  --dcheck          subset-and-fit function on the cached Setting D 10% predictions vs the 1%/10% rows of d_recal_labelmatched.csv (no test label).
  (full)            the analysis run: writes
                    --out_dir (default results): g13r_recal.csv, g13r_fits.csv, g13r_summary.txt
                    --gen_dir (default report/generated): macros_g13r.tex, macros_g13r_index.md (prefix gmpr), table_g13r.tex (tabular body)
Overwrite guard on all outputs (checked before any data is read). Hard cap 60 min for the whole script. Relative paths are relative to the project root (the script changes into it).
Run: PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts python scripts/g13r_recal.py [--fit_only|--identity_check|--negtest|--dcheck] --out_dir DIR [--gen_dir DIR]"""
import os, sys
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[_k] = "3"
os.chdir(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))   # repository root
sys.path[:0] = ["src", "scripts"]
import re, json, glob, argparse, time, hashlib
import numpy as np, pandas as pd, torch, torch.nn.functional as F
import xp
from data import CELL_TYPES
from models import ARCHS
from g5_bootstrap import seed_stats, seed_incl, label, NBOOT

T0 = time.time(); CAP_MIN = 60.0
def tick(where=""):
    if time.time() - T0 > CAP_MIN * 60: raise SystemExit(f"ABORT: the 60-minute cap of the script was exceeded ({where}); nothing further is computed or written")
RES_DIR, GEN_DIR = "results", "report/generated"
ap = argparse.ArgumentParser()
ap.add_argument("--batch", default="runs/G13_batch_r2"); ap.add_argument("--g13_dir", default=RES_DIR, help="folder holding g13_results.csv and g13_zs_preds_s*.npy (inputs)")
ap.add_argument("--out_dir", default=None); ap.add_argument("--gen_dir", default=None); ap.add_argument("--cache_dir", default=".cache/g13r_cache")
ap.add_argument("--fit_only", action="store_true"); ap.add_argument("--identity_check", action="store_true"); ap.add_argument("--negtest", action="store_true"); ap.add_argument("--dcheck", action="store_true")
A = ap.parse_args(); torch.set_num_threads(3)
assert sum([A.fit_only, A.identity_check, A.negtest, A.dcheck]) <= 1, "at most one mode flag"
MODE = "fit_only" if A.fit_only else "identity" if A.identity_check else "negtest" if A.negtest else "dcheck" if A.dcheck else "full"
FULLISH = MODE in ("full", "identity")   # only these modes may touch test labels / test metrics
CH, PA = "GMP", "CMP"; EXP = os.environ.get("EXP_ROOT", "final_project_exploration")
FR = (0.01, 0.1, 1.0); FRN = {0.01: "One", 0.1: "Ten", 1.0: "Hundred"}; FRP = {0.01: "1\\%", 0.1: "10\\%", 1.0: "100\\%"}; SEEDS = (0, 1, 2)
MODE_RUN = ("probe", "residual", "finetune"); NAME = {"probe": "probe", "residual": "(d)", "finetune": "(b)", "zs": "zero-shot", "rlm": "recal. zero-shot (label-matched)", "rval": "recal. zero-shot (validation fit)"}
CNM = {"probe": "Probe", "residual": "Dres", "finetune": "Ft"}; PFX = "gmpr"; SNM = {0: "Zero", 1: "One", 2: "Two"}
LOG = []
def say(s=""): LOG.append(s); print(s, flush=True)

# ------------------------------------------------------------------ output folders and overwrite guard (before any data is read)
def inside(a, b):   # realpath prefix matching: a is b or lies under b
    a, b = os.path.realpath(a), os.path.realpath(b); return a == b or a.startswith(b + os.sep)
if MODE == "full": OUT, GEN = A.out_dir or RES_DIR, A.gen_dir or GEN_DIR
else:
    if A.out_dir is None and MODE in ("fit_only", "identity"): raise SystemExit(f"--out_dir (a scratch folder) is required in mode {MODE}")
    OUT, GEN = A.out_dir, A.gen_dir
    if any(x is not None and (inside(x, RES_DIR) or inside(x, GEN_DIR)) for x in (OUT, GEN)): raise SystemExit(f"mode {MODE} never writes to results/ or report/generated/")
    if MODE == "identity" and GEN is None: raise SystemExit("--gen_dir (a scratch folder) is required in mode identity")
OUTF = {"full": [(OUT, "g13r_recal.csv"), (OUT, "g13r_fits.csv"), (OUT, "g13r_summary.txt"), (GEN, "macros_g13r.tex"), (GEN, "macros_g13r_index.md"), (GEN, "table_g13r.tex")],
        "identity": [(OUT, "g13r_recal.csv"), (OUT, "g13r_fits.csv"), (OUT, "g13r_summary.txt"), (OUT, "identity_check.txt"), (GEN, "macros_g13r.tex"), (GEN, "macros_g13r_index.md"), (GEN, "table_g13r.tex")],
        "fit_only": [(OUT, "g13r_fits.csv"), (OUT, "g13r_fitonly_checks.txt")], "negtest": [], "dcheck": []}[MODE]
_ex = [f"{p}/{n}" for p, n in OUTF if os.path.exists(f"{p}/{n}")]
if _ex: raise SystemExit(f"refusing to overwrite existing outputs: {_ex}")

# ------------------------------------------------------------------ data (test labels only in full / identity)
d = xp.D(); tr, va, te = d.tr, d.va, d.te; Yc = d.Y[CH].values; yva, ytr = Yc[va], Yc[tr]
yte = Yc[te] if FULLISH else None
assert np.all(np.diff(tr) > 0)   # tr is sorted (np.where), needed for the subset lookups
def mse(p, y): return float(((np.asarray(p, float) - y) ** 2).mean())
def valsel(m):
    log = m["log"]; k = "val_sel" if all("val_sel" in e for e in log) else "val_hsc_mse"; e = min(log, key=lambda e: e[k]); return float(e["val_hsc_mse"]), int(e["epoch"])
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

# ------------------------------------------------------------------ subsets and affine fit (the same functions serve the Setting D check)
def draw_subset(s, f):
    """train.py:43,74-75: np.random.seed(s) then np.random.choice(tr, max(1, int(len(tr) * f)), replace=False) for f < 1; all train peaks for f = 1. Nothing else calls the global RNG in between."""
    if f >= 1: return tr.copy()
    np.random.seed(s); return np.random.choice(tr, max(1, int(len(tr) * f)), replace=False)
def affine_fit(z, y): b, a = np.polyfit(np.asarray(z, np.float64), np.asarray(y, np.float64), 1); return float(a), float(b)
def subset_fit(S, zidx, z, y_all):
    """Fit y = a + b z on the peaks S; z is given for the peaks zidx (any order). Returns intercept, slope and the z values on S."""
    zidx = np.asarray(zidx); o = np.argsort(zidx); pos = np.searchsorted(zidx[o], S); assert (pos < len(zidx)).all() and (zidx[o][pos] == S).all(), "subset peaks missing from the z table"
    zS = np.asarray(z)[o][pos]; a, b = affine_fit(zS, y_all[S]); return a, b, zS

if MODE == "dcheck":   # Setting D precedent (d_recal_labelmatched.py): same subset function, same fit function, cached ctx4k 10% predictions; labels = HSC train labels only
    Dlm = pd.read_csv(f"{RES_DIR}/d_recal_labelmatched.csv"); H = d.hsc; worst = 0.0
    for s in SEEDS:
        sub10, sub1 = draw_subset(s, 0.1), draw_subset(s, 0.01); assert set(sub1) <= set(sub10); p10 = np.load(f".cache/recal_lm_cache/ctx4k_s{s}_f0.1.npy"); assert len(p10) == len(sub10)
        for f, sub in ((0.01, sub1), (0.1, sub10)):
            a, b, _ = subset_fit(sub, sub10, p10, H); ref = Dlm[(Dlm.seed == s) & np.isclose(Dlm.frac, f)].iloc[0]
            assert int(ref.n_fit) == len(sub); dd = max(abs(a - ref.intercept), abs(b - ref.slope)); worst = max(worst, dd)
            say(f"dcheck seed {s} frac {f:g}: n {len(sub)} slope {b:.10f} (csv {ref.slope:.10f}) intercept {a:.10f} (csv {ref.intercept:.10f}) max abs diff {dd:.2e}")
    say(f"dcheck {'PASS' if worst <= 1e-9 else 'FAIL'}: max abs diff over the 6 rows {worst:.2e} (tolerance 1e-9)"); sys.exit(0 if worst <= 1e-9 else 1)

# ------------------------------------------------------------------ run discovery (as g13_analysis.py; transfer runs only)
RUNS, PRE, RARGS = {}, {}, {}
for p in sorted(glob.glob(f"{A.batch}/**/metrics.json", recursive=True)):
    m = json.load(open(p)); a = m["args"]; dd = os.path.dirname(p)
    if a["mode"] == "multitask" and a.get("drop_ct") == CH:
        assert int(a["seed"]) not in PRE, ("duplicate pretrain", dd); PRE[int(a["seed"])] = dd
        assert a.get("arch") == "base" and int(a.get("ctx", 0)) == 1000, ("pretrain recipe", dd, a.get("arch"), a.get("ctx"))
    elif a["mode"] in MODE_RUN and a.get("child") == CH and a.get("parent") == PA and float(a["frac"]) in FR:
        k = (a["mode"], float(a["frac"]), int(a["seed"])); assert k not in RUNS, ("duplicate run", k, dd); RUNS[k] = dd; RARGS[k] = a
        assert a.get("arch") == "base" and int(a.get("ctx", 0)) == 1000 and not a.get("shuffle_labels") and not a.get("max_train"), ("run recipe", dd, a.get("arch"), a.get("ctx"), a.get("shuffle_labels"), a.get("max_train"))
for k, a in RARGS.items():   # every transfer run must have started from the pretrain of its own seed
    assert k[2] in PRE, ("no pretrain for seed", k)
    assert os.path.realpath(os.path.dirname(a["pretrained"])) == os.path.realpath(PRE[k[2]]), ("pretrain pairing", k, a["pretrained"], PRE[k[2]])
need = [(m, f, s) for m in MODE_RUN for f in FR for s in SEEDS]; miss = [k for k in need if k not in RUNS]
assert not miss and len(RUNS) == 27 and sorted(PRE) == list(SEEDS), ("run discovery", miss, len(RUNS), sorted(PRE))
say(f"mode {MODE}; batch {A.batch}; transfer runs found {len(RUNS)} of 27, pretrains {sorted(PRE)}; child {CH}, parent {PA}")
PRE_CKPT = {s: f"{PRE[s]}/model.pt" for s in SEEDS}; PRE_SHA = {s: sha256(PRE_CKPT[s]) for s in SEEDS}
RUN_PRE_SHA = {k: sha256(a["pretrained"]) for k, a in RARGS.items()}   # sha256 of the checkpoint each run actually started from
for k in RUNS: assert RUN_PRE_SHA[k] == PRE_SHA[k[2]], ("run pretrain checkpoint differs from the pretrain of its seed", k)
CHECKS = []   # (id, ok, text)
def check(i, ok, text): CHECKS.append((i, bool(ok), text)); say(f"CHECK {i}: {'PASS' if ok else 'FAIL'} - {text}")

# ------------------------------------------------------------------ (a) subsets
SUB = {}
for s in SEEDS:
    for f in FR: SUB[(s, f)] = draw_subset(s, f)
    assert len(set(SUB[(s, 0.01)])) == len(SUB[(s, 0.01)]) and len(set(SUB[(s, 0.1)])) == len(SUB[(s, 0.1)])
sizes, nest = [], []
for s in SEEDS:
    nest.append(bool(set(SUB[(s, 0.01)]) <= set(SUB[(s, 0.1)])))
    for f in FR:
        nt = {m: int(json.load(open(f"{RUNS[(m, f, s)]}/metrics.json"))["n_train"]) for m in MODE_RUN}
        sizes.append(all(v == len(SUB[(s, f)]) for v in nt.values()))
        if not sizes[-1]: say(f"  subset size mismatch seed {s} frac {f}: |S| {len(SUB[(s, f)])} n_train {nt}")
check("a", all(sizes) and all(nest), f"|S_(s,f)| equals n_train of the probe/(d)/(b) runs for all {len(sizes)} (s, f) cells (sizes " + ", ".join(str(len(SUB[(0, f)])) for f in FR) + f"); 1% subset inside the 10% subset for all seeds: {all(nest)}")
assert all(sizes) and all(nest), "check (a) failed"

# ------------------------------------------------------------------ zero-shot CMP head: ONE prediction function (train, validation, test)
SEQ = np.load(f"{EXP}/data/processed/seq_idx_uint8.npy", mmap_mode="r"); pi = CELL_TYPES.index(PA)
def load_net(s):
    m = ARCHS["base"](len(CELL_TYPES)); m.load_state_dict(torch.load(PRE_CKPT[s], map_location="cpu")); m.eval(); return m
def zs_predict(net, idx):
    """CMP-head output of the pretrain on the peaks idx (CPU, batch 1024, sorted-index reading as in g13_analysis.py); float64 array aligned to idx."""
    idx = np.asarray(idx); o = np.argsort(idx); out = []
    with torch.no_grad():
        for i in range(0, len(o), 1024):
            x = torch.from_numpy(np.asarray(SEQ[idx[o[i:i + 1024]]])).long(); out.append(net(F.one_hot(x, 5)[..., :4].permute(0, 2, 1).float())[:, pi].numpy()); tick("zero-shot inference")
    P = np.empty(len(idx)); P[o] = np.concatenate(out); return P
os.makedirs(A.cache_dir, exist_ok=True); CF = {s: f"{A.cache_dir}/ztrain_{PRE_SHA[s]}.npy" for s in SEEDS}
NETS = {}
t = time.time(); S0 = SUB[(0, 0.01)]; NETS[0] = load_net(0); zsub0 = zs_predict(NETS[0], S0); dt = time.time() - t
rate = len(S0) / dt; n_all = 3 * len(tr) + 3 * (len(va) + len(te)); est = n_all / rate / 60
say(f"[timing, not written to any output] seed 0, 1% subset ({len(S0)} peaks): {dt:.1f} s = {rate:.0f} peaks/s; extrapolation for {3 * len(tr)} train + {3 * (len(va) + len(te))} validation/test peaks (uncached): {est:.1f} min")
if est > CAP_MIN and not all(os.path.exists(CF[s]) for s in SEEDS): raise SystemExit(f"ABORT: extrapolated runtime {est:.1f} min exceeds the {CAP_MIN:.0f}-minute cap")
ZTR, ZVT = {}, {}
for s in SEEDS:
    if s not in NETS: NETS[s] = load_net(s)
    if os.path.exists(CF[s]):
        ZTR[s] = np.load(CF[s]); assert ZTR[s].shape == (len(tr),) and ZTR[s].dtype == np.float64, ("bad cache", CF[s]); say(f"seed {s}: train-peak zero-shot predictions from cache ({PRE_SHA[s][:12]})")
    else:
        t = time.time(); ZTR[s] = zs_predict(NETS[s], tr); np.save(CF[s], ZTR[s]); say(f"seed {s}: train-peak zero-shot predictions computed in {(time.time() - t) / 60:.1f} min and cached ({PRE_SHA[s][:12]})")
    ZVT[s] = zs_predict(NETS[s], np.concatenate([va, te]))   # same call as g13_analysis.py (validation then test)
    chk = np.sort(np.random.RandomState(1000 + s).choice(len(tr), 1000, replace=False)); fresh_cmp = float(np.abs(zs_predict(NETS[s], tr[chk]) - ZTR[s][chk]).max())   # fresh (other batch composition) vs cached train predictions
    say(f"[info, not written] seed {s}: max |fresh predictions on 1000 random train peaks - cached/full-pass predictions| = {fresh_cmp:.2e}"); assert fresh_cmp <= 1e-5, ("train-peak prediction path differs from fresh inference", s, fresh_cmp)
sub_cmp = float(np.abs(zsub0 - ZTR[0][np.searchsorted(tr, S0)]).max()); say(f"[info, not written] max |1% subset predictions - same peaks from the full train pass| (different batch composition): {sub_cmp:.2e}"); assert sub_cmp <= 1e-5, ("1% subset predictions differ from the full train pass", sub_cmp)
dz = []
for s in SEEDS:
    saved = np.load(f"{A.g13_dir}/g13_zs_preds_s{s}.npy"); assert saved.shape == ZVT[s].shape, (saved.shape, ZVT[s].shape); dz.append(float(np.abs(ZVT[s] - saved.astype(np.float64)).max()))
check("b", max(dz) <= 1e-5, "zero-shot validation+test predictions from the single prediction function equal g13_zs_preds_s{s}.npy: max abs diff per seed " + ", ".join(f"{x:.2e}" for x in dz) + " (tolerance 1e-5)")
assert max(dz) <= 1e-5, "check (b) failed"

# ------------------------------------------------------------------ fits
FIT = {}   # (s, f) -> dict
for s in SEEDS:
    zva = ZVT[s][:len(va)]
    for f in FR:
        S = SUB[(s, f)]; a, b, zS = subset_fit(S, tr, ZTR[s], Yc); yS = Yc[S]
        FIT[(s, f)] = dict(seed=s, frac=f, a=a, b=b, n=len(S), pre_sha=PRE_SHA[s], train_mse=mse(a + b * zS, yS), train_mse_id=mse(zS, yS), val_mse=mse(a + b * zva, yva), val_mse_id=mse(zva, yva))
VFIT = {}
for s in SEEDS:
    zva = ZVT[s][:len(va)]; a, b = affine_fit(zva, yva); VFIT[s] = dict(seed=s, a=a, b=b, n=len(va), pre_sha=PRE_SHA[s], val_mse=mse(a + b * zva, yva), val_mse_id=mse(zva, yva),
                                                                          train_mse=mse(a + b * ZTR[s], ytr), train_mse_id=mse(ZTR[s], ytr))
exp_slopes = (0.81, 0.88, 0.98)
check("c", all(round(VFIT[s]["b"], 2) == exp_slopes[s] for s in SEEDS), "R_VAL slopes (fit on all validation peaks) " + ", ".join(f"seed {s}: {VFIT[s]['b']:.4f}" for s in SEEDS) + " round to 0.81 / 0.88 / 0.98 (g13_recheck.py:46)")
bad = [(k, v["train_mse"], v["train_mse_id"]) for k, v in FIT.items() if not v["train_mse"] <= v["train_mse_id"] + 1e-12]
check("d", not bad, "least-squares sanity check: per fit, R_LM training MSE on S <= identity map's training MSE on S (all 9 fits" + ("; violations " + str(bad) if bad else "") + "); cannot detect index misalignment, the identity map lies inside the affine family")
say("fits (R_LM on S_(s,f); training and validation MSE; validation is out of sample):")
for (s, f), v in sorted(FIT.items()): say(f"  seed {s} frac {f:<4g} n {v['n']:6d} slope {v['b']:.4f} intercept {v['a']:+.4f} | train MSE {v['train_mse']:.5f} (identity {v['train_mse_id']:.5f}) | val MSE {v['val_mse']:.5f} (zero-shot {v['val_mse_id']:.5f})")
for s in SEEDS: say(f"  seed {s} R_VAL (all validation peaks, in sample) n {VFIT[s]['n']} slope {VFIT[s]['b']:.4f} intercept {VFIT[s]['a']:+.4f} | val MSE {VFIT[s]['val_mse']:.5f} (zero-shot {VFIT[s]['val_mse_id']:.5f})")
FITCOLS = ["seed", "frac", "fit_on", "n_fit", "slope", "intercept", "train_mse", "val_mse", "test_mse"]
def fit_rows(AB, VAB, test):
    """AB/VAB: (intercept, slope) actually used per (s, f) / s. train_mse: on S for label-matched fits, on all train peaks for validation fits and zero-shot rows."""
    rows = []
    for s in SEEDS:
        zva, zte = ZVT[s][:len(va)], ZVT[s][len(va):]
        rows.append(dict(seed=s, frac=0.0, fit_on="none (zero-shot, identity)", n_fit=0, slope=1.0, intercept=0.0, train_mse=mse(ZTR[s], ytr), val_mse=mse(zva, yva), test_mse=mse(zte, yte) if test else np.nan))
        for f in FR:
            a, b = AB[(s, f)]; S = SUB[(s, f)]; zS = ZTR[s][np.searchsorted(tr, S)]
            rows.append(dict(seed=s, frac=f, fit_on="train subset S(s,f)" + (" [IDENTITY CHECK: a=0, b=1]" if MODE == "identity" else ""), n_fit=len(S), slope=b, intercept=a, train_mse=mse(a + b * zS, Yc[S]),
                             val_mse=mse(a + b * zva, yva), test_mse=mse(a + b * zte, yte) if test else np.nan))
        a, b = VAB[s]
        rows.append(dict(seed=s, frac=0.0, fit_on="all validation peaks" + (" [IDENTITY CHECK: a=0, b=1]" if MODE == "identity" else ""), n_fit=len(va), slope=b, intercept=a, train_mse=mse(a + b * ZTR[s], ytr),
                         val_mse=mse(a + b * zva, yva), test_mse=mse(a + b * zte, yte) if test else np.nan))
    return pd.DataFrame(rows, columns=FITCOLS)
REAL_AB = {k: (v["a"], v["b"]) for k, v in FIT.items()}; REAL_VAB = {s: (v["a"], v["b"]) for s, v in VFIT.items()}

if MODE == "fit_only":   # exits before any test label enters a computation
    os.makedirs(OUT, exist_ok=True); fr = fit_rows(REAL_AB, REAL_VAB, False)
    for c in ("slope", "intercept", "train_mse", "val_mse"): fr[c] = fr[c].round(10)
    fr.to_csv(f"{OUT}/g13r_fits.csv", index=False)
    body = ["recalibration control --fit_only (no test label used; test_mse column empty)", f"inputs: {A.batch} (27 transfer runs: metrics.json args/n_train; 3 pretrains: model.pt), {A.g13_dir}/g13_zs_preds_s*.npy, peak table (train and validation labels only), seed table: " +
            ", ".join(f"P_{s} sha256 {PRE_SHA[s]}" for s in SEEDS), ""] + [f"CHECK {i}: {'PASS' if ok else 'FAIL'} - {t_}" for i, ok, t_ in CHECKS if i in "abcd"] + [""] + [x for x in LOG if x.startswith("  seed") or x.startswith("fits (")]
    open(f"{OUT}/g13r_fitonly_checks.txt", "w").write("\n".join(body) + "\n"); say(f"wrote {OUT}/g13r_fits.csv and {OUT}/g13r_fitonly_checks.txt")
    sys.exit(0 if all(ok for _, ok, _ in CHECKS) else 1)
assert all(ok for _, ok, _ in CHECKS), "a correctness check failed; no test metric computed"   # (a)-(d) must pass before any test label is used

# ------------------------------------------------------------------ pairing assert (fit and run must come from the same pretrain checkpoint and the same (seed, frac))
def pair_assert(run_key, fit):
    mode, f, s = run_key
    assert fit["seed"] == s and np.isclose(fit["frac"], f), ("fit/run (seed, frac) mismatch", run_key, fit["seed"], fit["frac"])
    assert fit["pre_sha"] == RUN_PRE_SHA[run_key], ("the recalibration fit was made on a different pretrain checkpoint than the one this run started from", run_key, fit["seed"], fit["pre_sha"][:12], RUN_PRE_SHA[run_key][:12])
if MODE == "negtest":
    for k in sorted(RUNS): pair_assert(k, FIT[((k[2] + 1) % 3, k[1])])   # R_LM of seed (s+1)%3 paired with run s: must fire before anything is written or any test metric computed
    raise SystemExit("NEGTEST FAILED: the mismatched pairing did not trigger an assert")
for k in sorted(RUNS): pair_assert(k, FIT[(k[2], k[1])])
for s in SEEDS: assert VFIT[s]["pre_sha"] == PRE_SHA[s]

# ------------------------------------------------------------------ macro names (structure only, no values) and collision check, BEFORE any test metric exists
def struct_names():
    N = []
    for b in MODE_RUN:
        for f in FR:
            base = f"{PFX}Gap{CNM[b]}Lm{FRN[f]}"; N += [base + x for x in ("", "Lo", "Hi", "CILo", "CIHi", "Sd", "Label", "Signs", "Val", "ValRule", "Agree", "GThirteenReal", "Reading")]
            N += [f"{PFX}Rval{CNM[b]}{FRN[f]}" + x for x in ("", "Sd", "Signs")] + [f"{PFX}Dec{CNM[b]}{FRN[f]}" + x for x in ("Total", "TermLm", "TermAd")]
    for f in FR: N += [f"{PFX}LmZs{FRN[f]}" + x for x in ("", "Sd", "Signs")] + [f"{PFX}MseLm{FRN[f]}", f"{PFX}SdMseLm{FRN[f]}"]
    for s in SEEDS:
        N += [f"{PFX}RvalSlopeSeed{SNM[s]}", f"{PFX}RvalInterceptSeed{SNM[s]}"] + [f"{PFX}{x}Seed{SNM[s]}{FRN[f]}" for f in FR for x in ("LmSlope", "LmIntercept")]
    return N + [f"{PFX}MseRval", f"{PFX}SdMseRval"]
STRUCT = struct_names(); assert len(STRUCT) == len(set(STRUCT)) and all(re.fullmatch("[A-Za-z]+", n) for n in STRUCT)
for fn in ("macros.tex", "macros_g13.tex", "macros_rtrain.tex"):   # collision check against the existing generated macro files (always report/generated)
    fp = f"{GEN_DIR}/{fn}"
    if os.path.exists(fp):
        old = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", open(fp).read())); assert not (set(STRUCT) & old), ("macro name collision with " + fn, sorted(set(STRUCT) & old)[:5])
    else: assert fn == "macros_rtrain.tex", ("missing macro file for the collision check", fp)
# ------------------------------------------------------------------ entities (from here on test labels are used; full mode only)
AB = {k: ((0.0, 1.0) if MODE == "identity" else v) for k, v in REAL_AB.items()}; VAB = {s: ((0.0, 1.0) if MODE == "identity" else v) for s, v in REAL_VAB.items()}
blk = pd.factorize(d.block[te])[0]; nb = blk.max() + 1; cnt = np.bincount(blk, minlength=nb)
I = np.random.RandomState(0).randint(0, nb, (NBOOT, nb)); den = cnt[I].sum(1)
def boot(diff):
    S = np.bincount(blk, weights=diff, minlength=nb); m = S[I].sum(1) / den; return diff.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), m.std(ddof=1)
ENT = {}
for (mode, f, s), dd in sorted(RUNS.items()):
    m = json.load(open(f"{dd}/metrics.json")); v, ep = valsel(m); p = np.load(f"{dd}/test_preds.npy").ravel(); assert p.shape == yte.shape, (dd, p.shape)
    ENT[(mode, f, s)] = dict(val=v, test=mse(p, yte), pred=p)
for s in SEEDS:
    zva, zte = ZVT[s][:len(va)], ZVT[s][len(va):]; ENT[("zs", 0.0, s)] = dict(val=mse(zva, yva), test=mse(zte, yte), pred=zte)
    a, b = VAB[s]; pv, pt = a + b * zva, a + b * zte; ENT[("rval", 0.0, s)] = dict(val=mse(pv, yva), test=mse(pt, yte), pred=pt)
    for f in FR:
        a, b = AB[(s, f)]; pv, pt = a + b * zva, a + b * zte; ENT[("rlm", f, s)] = dict(val=mse(pv, yva), test=mse(pt, yte), pred=pt)
def K(n, f, s): return (n, 0.0 if n in ("zs", "rval") else f, s)
def cmp_row(a, b, f, tag):
    ka = [K(a, f, s) for s in SEEDS]; kb = [K(b, f, s) for s in SEEDS]
    dt = [ENT[x]["test"] - ENT[z]["test"] for x, z in zip(ka, kb)]; dv = [ENT[x]["val"] - ENT[z]["val"] for x, z in zip(ka, kb)]
    D = np.mean([(ENT[x]["pred"] - yte) ** 2 - (ENT[z]["pred"] - yte) ** 2 for x, z in zip(ka, kb)], 0)
    mp, lo, hi, seb = boot(D); n, mean, sd, signs, rule = seed_stats(dt); df, slo, shi = seed_incl(mean, sd, seb, n); nv, vmean, vsd, vsigns, vrule = seed_stats(dv)
    agree = (vrule == "real" and rule == "real" and np.sign(vmean) == np.sign(mean)) or (vrule != "real" and rule != "real")
    lab = label(rule, slo, shi)
    return dict(kind=tag, method=a, frac=f, comparison=f"{NAME[a]} - R_LM", n_seeds=n, mean_diff=mean, sd_diff=sd, seed_signs=signs, seed_rule=rule, ci_lo=lo, ci_hi=hi, se_block=seb, df=df, si_lo=slo, si_hi=shi,
                label=lab, label_block_ci=label(rule, lo, hi), beats_ok=bool(abs(mean) >= 0.04 and lab == "real"), mean_diff_val=vmean, sd_val=vsd, seed_signs_val=vsigns, seed_rule_val=vrule, agree=bool(agree),
                d_s0=dt[0], d_s1=dt[1], d_s2=dt[2])

# ------------------------------------------------------------------ rows
REPL = pd.read_csv(f"{A.g13_dir}/g13_results.csv"); H1 = REPL[REPL.hypothesis == "H1"]; assert len(H1) == 9
def g13_row(b, f):
    q = H1[(H1.comparison == f"{NAME[b]} - zero-shot") & np.isclose(H1.frac, f)]; assert len(q) == 1, (b, f); return q.iloc[0]
PRIM, DESC_V, DESC_L, DEC = [], {}, {}, []
for b in MODE_RUN:
    for f in FR: PRIM.append(cmp_row(b, "rlm", f, "primary"))
for b in MODE_RUN:   # descriptive: adapted - R_VAL
    for f in FR:
        dt = [ENT[K(b, f, s)]["test"] - ENT[K("rval", f, s)]["test"] for s in SEEDS]; n, mean, sd, signs, _r = seed_stats(dt); DESC_V[(b, f)] = dict(kind="desc_vs_rval", method=b, frac=f, comparison=f"{NAME[b]} - R_VAL", n_seeds=n, mean_diff=mean, sd_diff=sd, seed_signs=signs, d_s0=dt[0], d_s1=dt[1], d_s2=dt[2])
for f in FR:   # descriptive: R_LM - zero-shot
    dt = [ENT[("rlm", f, s)]["test"] - ENT[("zs", 0.0, s)]["test"] for s in SEEDS]; n, mean, sd, signs, _r = seed_stats(dt); DESC_L[f] = dict(kind="desc_rlm_zs", method="rlm", frac=f, comparison="R_LM - zero-shot", n_seeds=n, mean_diff=mean, sd_diff=sd, seed_signs=signs, d_s0=dt[0], d_s1=dt[1], d_s2=dt[2])
MAXDEC = 0.0; MAXG13 = 0.0
for x in PRIM:
    b, f = x["method"], x["frac"]; g = g13_row(b, f); t_lm, t_ad = DESC_L[f]["mean_diff"], x["mean_diff"]; own = float(np.mean([ENT[K(b, f, s)]["test"] - ENT[("zs", 0.0, s)]["test"] for s in SEEDS]))
    dd_ = abs(t_lm + t_ad - float(g.mean_diff)); MAXDEC = max(MAXDEC, dd_); MAXG13 = max(MAXG13, abs(own - float(g.mean_diff)))
    assert dd_ <= 1e-6, ("decomposition does not reproduce the H1 mean", b, f, t_lm, t_ad, float(g.mean_diff)); assert abs(own - float(g.mean_diff)) <= 1e-6, ("adapted - zero-shot mean differs from g13_results.csv", b, f)
    DEC.append(dict(kind="decomp", method=b, frac=f, comparison=f"{NAME[b]} - zero-shot = (R_LM - zero-shot) + ({NAME[b]} - R_LM)", n_seeds=3, g13_h1_mean=float(g.mean_diff), term_rlm_minus_zs=t_lm, term_adapted_minus_rlm=t_ad, sum_terms=t_lm + t_ad, sum_minus_g13=t_lm + t_ad - float(g.mean_diff)))
    x["g13_real_cell"] = bool(g.label == "real"); x["g13_label"] = g.label
def reading(x):
    lab, mean, ag, rv = x["label"], x["mean_diff"], x["agree"], DESC_V[(x["method"], x["frac"])]["seed_signs"]
    if not x["g13_real_cell"]:   # pre-specified reading: prose only for the four cells labelled real in the replication; the other five get number and label only
        nmd = lab == "no measurable difference"
        return ("LabelOnlyNmd" if nmd else "LabelOnly"), f"not a replication-real cell: number and label only, no directional statement (pre-registered rule); label {lab}" + ("; NMD mechanical, never 'adaptation is recalibration'" if nmd else "")
    if lab == "real":
        if not ag: return "NotClaimable", "real on test, validation seed rule disagrees -> report number and label; not claimable (validation disagrees)"
        if mean < 0:
            if rv == "3/3 neg": return "NotRescaling", "real<0, val agrees, adapted - R_VAL 3/3 neg -> not accounted for by 2-parameter rescaling of the parent head (exploratory)"
            return "DependsOnReference", "real<0, val agrees, adapted - R_VAL not 3/3 neg -> lower than the label-matched recalibration, but a validation-fitted recalibration comes within Z; depends on the reference"
        return "RecalLower", "real>0, val agrees -> the recalibrated zero-shot head had lower test MSE than the method (no 'beats')"
    if x["g13_real_cell"]:
        s_ = "not real where the replication labelled adapted - zero-shot real -> a 2-parameter recalibration fitted on the same labelled peaks comes within the gap (quote both decomposition terms; not 'explains')"
        return ("WithinGapNmd", s_ + "; NMD (mechanical): never 'adaptation is recalibration'") if lab == "no measurable difference" else ("WithinGap", s_)
for x in PRIM: x["reading_code"], x["reading"] = reading(x)
ROUND6 = ("mean_diff", "sd_diff", "ci_lo", "ci_hi", "se_block", "si_lo", "si_hi", "mean_diff_val", "sd_val", "d_s0", "d_s1", "d_s2", "g13_h1_mean", "term_rlm_minus_zs", "term_adapted_minus_rlm", "sum_terms")
RECOLS = ["kind", "method", "frac", "comparison", "n_seeds", "mean_diff", "sd_diff", "seed_signs", "seed_rule", "ci_lo", "ci_hi", "se_block", "df", "si_lo", "si_hi", "label", "label_block_ci", "beats_ok",
          "mean_diff_val", "sd_val", "seed_signs_val", "seed_rule_val", "agree", "g13_real_cell", "g13_label", "reading_code", "reading", "d_s0", "d_s1", "d_s2", "g13_h1_mean", "term_rlm_minus_zs", "term_adapted_minus_rlm", "sum_terms", "sum_minus_g13"]
RES = pd.DataFrame(PRIM + list(DESC_V.values()) + list(DESC_L.values()) + DEC, columns=RECOLS)
for c in ROUND6: RES[c] = RES[c].round(6)
RES["df"] = RES.df.round(3); RES["sum_minus_g13"] = RES.sum_minus_g13.round(9)
FITS = fit_rows(AB, VAB, True)
for c in ("slope", "intercept", "train_mse", "val_mse", "test_mse"): FITS[c] = FITS[c].round(10)
P = RES[RES.kind == "primary"].reset_index(drop=True)

# ------------------------------------------------------------------ identity check (g)
if MODE == "identity":
    NUM = ("mean_diff", "sd_diff", "ci_lo", "ci_hi", "si_lo", "si_hi", "mean_diff_val", "se_block", "df", "sd_val"); EXACT = ("label", "seed_signs", "agree", "seed_rule", "label_block_ci", "beats_ok", "seed_signs_val", "seed_rule_val")
    IDL = ["identity check (g): R_LM and R_VAL replaced by a = 0, b = 1; compared with the nine H1 rows of " + f"{A.g13_dir}/g13_results.csv (inputs only; no recalibrated head exists)", ""]; worst = {c: 0.0 for c in NUM}; exact_ok = True
    for _, x in P.iterrows():
        g = g13_row(x.method, x.frac); ex = {c: bool(x[c] == g[c]) for c in EXACT}; exact_ok &= all(ex.values())
        for c in NUM: worst[c] = max(worst[c], abs(float(x[c]) - float(g[c])))
        IDL.append(f"  {x.method:9s} {x.frac:5.2f}: label {x.label} vs {g.label}; seed signs {x.seed_signs} vs {g.seed_signs}; agree {x.agree} vs {g.agree}; exact columns equal: {all(ex.values())}" + ("" if all(ex.values()) else f" (differing: {[c for c, v in ex.items() if not v]})"))
    IDL += ["", "max abs difference per numeric column over the nine rows (tolerance 1e-6): " + ", ".join(f"{c} {v:.2e}" for c, v in worst.items())]
    dsc = max(abs(DESC_V[(b, f)]["mean_diff"] - float(g13_row(b, f).mean_diff)) for b in MODE_RUN for f in FR); dl = max(abs(DESC_L[f]["mean_diff"]) for f in FR); dsum = max(abs(r["sum_terms"] - r["g13_h1_mean"]) for r in DEC)
    IDL.append(f"descriptive path: max |adapted - R_VAL mean - H1 mean| {dsc:.2e}; max |R_LM - zero-shot mean| {dl:.2e} (must be 0); max |sum of the two decomposition terms - H1 mean| {dsum:.2e}")
    ok = exact_ok and max(worst.values()) <= 1e-6 and dsc <= 1e-6 and dl <= 1e-12 and dsum <= 1e-6
    IDL.append(f"CHECK g: {'PASS' if ok else 'FAIL'}"); say("\n".join(IDL)); os.makedirs(OUT, exist_ok=True)
    open(f"{OUT}/identity_check.txt", "w").write("\n".join(IDL) + "\n")

# ------------------------------------------------------------------ outputs
os.makedirs(OUT, exist_ok=True); os.makedirs(GEN, exist_ok=True)
hdr = ("IDENTITY CHECK (R_LM and R_VAL replaced by a = 0, b = 1; not the recalibration control result)" if MODE == "identity" else "recalibration control result")
inputs = f"inputs: {A.batch} (metrics.json, test_preds.npy of 27 transfer runs; model.pt of 3 pretrains), {A.g13_dir}/g13_zs_preds_s*.npy, {A.g13_dir}/g13_results.csv, peak table and seq_idx_uint8.npy under {EXP}/data"
S_ = [f"{hdr} - exploratory control, added after the replication results and the zero-shot head's validation-fitted slopes were known; cannot change the H1/H2 decisions.",
      inputs, "generated by scripts/g13r_recal.py", ""] + [f"CHECK {i}: {'PASS' if ok else 'FAIL'} - {t_}" for i, ok, t_ in CHECKS] + [""]
S_ += ["Fits (train_mse on S for label-matched fits, on all train peaks for validation fits and zero-shot rows):", FITS.to_string(index=False), ""]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
S_ += ["Primary rows (adapted - R_LM, test MSE, n = 3 seeds paired; label from the seed-inclusive interval):", P[["comparison", "frac", "mean_diff", "sd_diff", "seed_signs", "seed_rule", "ci_lo", "ci_hi", "si_lo", "si_hi", "label", "mean_diff_val", "seed_signs_val", "agree", "g13_real_cell"]].to_string(index=False), ""]
S_ += ["Descriptive, adapted - R_VAL (validation-fitted recalibration; in sample on validation; no label):", RES[RES.kind == "desc_vs_rval"][["comparison", "frac", "mean_diff", "sd_diff", "seed_signs", "d_s0", "d_s1", "d_s2"]].to_string(index=False), "",
       "Descriptive, R_LM - zero-shot per fraction (recalibration alone):", RES[RES.kind == "desc_rlm_zs"][["comparison", "frac", "mean_diff", "sd_diff", "seed_signs", "d_s0", "d_s1", "d_s2"]].to_string(index=False), "",
       "Exact decomposition of the three-seed means, mean(adapted - zero-shot) = mean(R_LM - zero-shot) + mean(adapted - R_LM) (sum asserted equal to the H1 mean, <= 1e-6; max |difference| " + f"{MAXDEC:.2e}):",
       RES[RES.kind == "decomp"][["method", "frac", "g13_h1_mean", "term_rlm_minus_zs", "term_adapted_minus_rlm", "sum_terms", "sum_minus_g13"]].to_string(index=False), "",
       "Pre-specified reading, applied mechanically (every statement quotes both decomposition terms; prose only for the four replication-real cells):"]
for _, x in P.iterrows():
    z = DESC_V[(x.method, x.frac)]; dc = RES[(RES.kind == "decomp") & (RES.method == x.method) & np.isclose(RES.frac, x.frac)].iloc[0]
    S_.append(f"  {x.method:9s} {x.frac:5.2f} [replication-real cell: {'yes' if x.g13_real_cell else 'no '}] {x.reading_code}: {x.reading} | terms: R_LM - zero-shot {dc.term_rlm_minus_zs:+.4f}, adapted - R_LM {dc.term_adapted_minus_rlm:+.4f}; Z (mean adapted - R_VAL) {z['mean_diff']:+.4f} signs {z['seed_signs']}")
S_ += ["", "Guards: (a) at each fraction the three method rows share the same R_LM predictions per seed, so they are correlated and do not count as three results; (b) the 9 comparisons are uncorrected and with n = 3 the seed rule is roughly a p = 0.07 test,",
       "so a spurious 'real' is possible; (c) the adapted runs chose their epoch on GMP validation labels, R_LM uses training labels only, R_VAL uses validation labels.",
       "Mirror bias: the runs' validation MSE is at the epoch selected on validation and is biased low for trained methods; R_LM's is not; the validation mirror therefore favours the adapted model.",
       "Every gap is below 0.04 unless shown otherwise: no 'beats / improves / outperforms'. No ratio or percentage is computed."]

# ------------------------------------------------------------------ macros (prefix gmpr, letters only; collision check) + table
MAC = []
def add(n, v, src): assert re.fullmatch("[A-Za-z]+", n), n; assert n not in {x[0] for x in MAC}, n; MAC.append((n, v, src))
def fm(v, dc): return f"{v:.{dc}f}"
def sg(v, dc): return "\\ensuremath{" + f"{v:+.{dc}f}" + "}"
def dcf(v): return 4 if abs(v) < 0.01 else 3
for _, x in P.iterrows():
    base = f"{PFX}Gap{CNM[x.method]}Lm{FRN[x.frac]}"; dc = dcf(x.mean_diff); src = f"g13r_recal.csv (primary, {x.comparison}, frac {x.frac:g})"
    add(base, sg(x.mean_diff, dc), src + " mean_diff"); add(base + "Lo", sg(x.si_lo, dc), src + " si_lo (seed-inclusive 95% interval)"); add(base + "Hi", sg(x.si_hi, dc), src + " si_hi")
    add(base + "CILo", sg(x.ci_lo, dc), src + " ci_lo (block bootstrap)"); add(base + "CIHi", sg(x.ci_hi, dc), src + " ci_hi")
    add(base + "Sd", fm(x.sd_diff, 4 if x.sd_diff < 0.01 else 3), src + " sd_diff"); add(base + "Label", x.label, src + " label (seed-inclusive interval)")
    add(base + "Signs", x.seed_signs.replace("neg", "negative").replace("pos", "positive"), src + " seed_signs")
    add(base + "Val", sg(x.mean_diff_val, dcf(x.mean_diff_val)), src + " mean_diff_val"); add(base + "ValRule", "real" if x.seed_rule_val == "real" else "noise", src + " seed_rule_val")
    add(base + "Agree", "yes" if x.agree else "no", src + " agree (seed rule on validation equals seed rule on test)")
    add(base + "GThirteenReal","yes" if x.g13_real_cell else "no", src + " g13_real_cell (label real in g13_results.csv for adapted - zero-shot)"); add(base + "Reading", x.reading_code, src + " reading_code (pre-specified reading, applied mechanically)")
for _, x in RES[RES.kind == "desc_vs_rval"].iterrows():
    base = f"{PFX}Rval{CNM[x.method]}{FRN[x.frac]}"; src = f"g13r_recal.csv (desc_vs_rval, {x.comparison}, frac {x.frac:g})"; dc = dcf(x.mean_diff)
    add(base, sg(x.mean_diff, dc), src + " mean_diff"); add(base + "Sd", fm(x.sd_diff, 4 if x.sd_diff < 0.01 else 3), src + " sd_diff"); add(base + "Signs", x.seed_signs.replace("neg", "negative").replace("pos", "positive"), src + " seed_signs")
for _, x in RES[RES.kind == "desc_rlm_zs"].iterrows():
    base = f"{PFX}LmZs{FRN[x.frac]}"; src = f"g13r_recal.csv (desc_rlm_zs, frac {x.frac:g})"; dc = dcf(x.mean_diff)
    add(base, sg(x.mean_diff, dc), src + " mean_diff"); add(base + "Sd", fm(x.sd_diff, 4 if x.sd_diff < 0.01 else 3), src + " sd_diff"); add(base + "Signs", x.seed_signs.replace("neg", "negative").replace("pos", "positive"), src + " seed_signs")
for _, x in RES[RES.kind == "decomp"].iterrows():
    base = f"{PFX}Dec{CNM[x.method]}{FRN[x.frac]}"; src = f"g13r_recal.csv (decomp, {x.method}, frac {x.frac:g})"
    add(base + "Total", sg(x.g13_h1_mean, 4), src + " g13_h1_mean"); add(base + "TermLm", sg(x.term_rlm_minus_zs, 4), src + " term_rlm_minus_zs"); add(base + "TermAd", sg(x.term_adapted_minus_rlm, 4), src + " term_adapted_minus_rlm")   # fixed 4 decimals so the printed terms add up
for s in SEEDS:
    q = FITS[(FITS.seed == s) & FITS.fit_on.str.startswith("all validation")].iloc[0]; add(f"{PFX}RvalSlopeSeed{SNM[s]}", fm(q.slope, 2), f"g13r_fits.csv R_VAL slope, seed {s}"); add(f"{PFX}RvalInterceptSeed{SNM[s]}", sg(q.intercept, 3), f"g13r_fits.csv R_VAL intercept, seed {s}")
    for f in FR:
        q = FITS[(FITS.seed == s) & np.isclose(FITS.frac, f) & FITS.fit_on.str.startswith("train subset")].iloc[0]
        add(f"{PFX}LmSlopeSeed{SNM[s]}{FRN[f]}", fm(q.slope, 3), f"g13r_fits.csv R_LM slope, seed {s}, frac {f:g}"); add(f"{PFX}LmInterceptSeed{SNM[s]}{FRN[f]}", sg(q.intercept, 3), f"g13r_fits.csv R_LM intercept, seed {s}, frac {f:g}")
for f in FR:
    q = FITS[np.isclose(FITS.frac, f) & FITS.fit_on.str.startswith("train subset")]; add(f"{PFX}MseLm{FRN[f]}", fm(q.test_mse.mean(), 3), f"g13r_fits.csv R_LM test MSE mean n={len(q)}"); add(f"{PFX}SdMseLm{FRN[f]}", fm(q.test_mse.std(ddof=1), 3), "sd of the same")
q = FITS[FITS.fit_on.str.startswith("all validation")]; add(f"{PFX}MseRval", fm(q.test_mse.mean(), 3), f"g13r_fits.csv R_VAL test MSE mean n={len(q)}"); add(f"{PFX}SdMseRval", fm(q.test_mse.std(ddof=1), 3), "sd of the same")
assert {n for n, _, _ in MAC} == set(STRUCT), "generated macro names differ from the pre-checked structural names"   # collision check was done on STRUCT before any test metric
RES.to_csv(f"{OUT}/g13r_recal.csv", index=False); FITS.to_csv(f"{OUT}/g13r_fits.csv", index=False); open(f"{OUT}/g13r_summary.txt", "w").write("\n".join(S_) + "\n")   # after the collision check
open(f"{GEN}/macros_g13r.tex", "w").write("\n".join([f"% recalibration control result macros ({hdr}). Generated by scripts/g13r_recal.py; do not edit by hand."] + [f"\\newcommand{{\\{n}}}{{{v}}}" for n, v, s in MAC]) + "\n")
open(f"{GEN}/macros_g13r_index.md", "w").write("\n".join(["# Recalibration control macro index (generated)", "", f"{len(MAC)} macros", "", "| macro | value | source |", "|---|---|---|"] + [f"| \\{n} | `{v}` | {s} |" for n, v, s in MAC]) + "\n")
T = ["% Recalibration control table body (adapted minus the zero-shot CMP head recalibrated on the same labelled peaks, R_LM; exploratory). Generated by scripts/g13r_recal.py; do not edit by hand.",
     f"% ({hdr}) Paired differences (first minus second) in test MSE, mean over n = 3 seeds; block CI = 95% 1 Mb block bootstrap over test peaks; seed-incl. interval = seed-inclusive 95% interval; Val. mean = mean validation-MSE difference (selected epoch for the run, out of sample for R_LM);",
     "% Val. seed rule agrees = seed rule on validation equals seed rule on test (same sign when real). The three methods at one fraction share the same R_LM predictions per seed (correlated rows); 9 uncorrected comparisons.",
     "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{@{}llccclcl@{}}", "\\toprule", "Comparison & Labelled peaks & Difference & Block CI & Seed-incl. interval & Label & Val.\\ mean & Val.\\ seed rule agrees \\\\", "\\midrule"]
for _, x in P.iterrows():
    dc = dcf(x.mean_diff); f_ = lambda v: f"{v:+.{dc}f}".replace("-", "$-$")
    T.append(f"{NAME[x.method]} - recal.\\ zero-shot & {FRP[x.frac]} & {f_(x.mean_diff)} & [{f_(x.ci_lo)}, {f_(x.ci_hi)}] & [{f_(x.si_lo)}, {f_(x.si_hi)}] & {x.label} & {f_(x.mean_diff_val)} & {'yes' if x.agree else 'no'} \\\\")
T += ["\\bottomrule", "\\end{tabular}%", "}"]
open(f"{GEN}/table_g13r.tex", "w").write("\n".join(T) + "\n")
say(f"wrote outputs to {OUT} and {GEN} ({len(MAC)} macros); total runtime {(time.time() - T0) / 60:.1f} min")
if MODE == "identity": sys.exit(0 if ok else 1)
