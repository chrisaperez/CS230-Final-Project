"""Calibration control (report Section 5.2): is "parent beats scratch at low data" partly a calibration effect?
For settings A (t03_runs.csv, base CNN, 1 kb) and C (t09_dres1k.csv, dres CNN, 1 kb), at 1% and 10%, seeds 0-2:
  re-predict the validation and test peaks of every scratch run from its saved model.pt (CPU; model built as train.py builds a scratch model from the run's
  metrics.json args: ARCHS[arch](1, drop=drop), state dict of the selected epoch), check the re-predicted test predictions against the saved test_preds.npy,
  fit y = a + b * prediction on the VALIDATION peaks (2 parameters, np.polyfit), evaluate on test; same validation-fitted affine for the zero-shot parent
  (as t11_affine_parent.py does). Gap = parent - scratch test MSE (negative = parent better), before and after recalibrating both; fraction closed = 1 - gap_after / gap_before.
Stops with exit code 2 if the max abs difference between re-predicted and saved test predictions exceeds --maxdiff (default 1e-3).
Inputs: results/t03_runs.csv, results/t09_dres1k.csv, run dirs named in their `run` column (model.pt, metrics.json, test_preds.npy), data/processed/seq_idx_uint8.npy,
data/processed/parent13_base_s{s}.npy (A parent), data/processed/parentMPP_dres1k_s{s}.npz (C parent).
Output: results/c1_calibration.csv (kind = seed | mean | sd | closed); predictions are cached in .cache/c1_cache/.
Run: PYTHONPATH=src:scripts python scripts/c1_calibration.py"""
import sys, os, json, numpy as np, pandas as pd, torch, torch.nn.functional as F
import xp
a = None
import argparse
ap = argparse.ArgumentParser(add_help=False); ap.add_argument("--maxdiff", type=float, default=1e-3); ap.add_argument("--cache", default=".cache/c1_cache"); ap.add_argument("--cached_only", action="store_true", help="use cached predictions only, skip runs without cache, write results/c1_calibration_partial.csv"); AR, _r = ap.parse_known_args()
sys.argv = [sys.argv[0]] + _r
EXP, MS1, OUT, _rest = xp.paths()
from models import ARCHS
d = xp.D(); H = d.hsc; va, te = d.va, d.te; torch.set_num_threads(3); os.makedirs(AR.cache, exist_ok=True)
SEQ = torch.from_numpy(np.load(f"{EXP}/data/processed/seq_idx_uint8.npy"))
def predict(model, idx, EB=2048):
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), EB): out.append(model(F.one_hot(SEQ[idx[i:i + EB]].long(), 5)[..., :4].permute(0, 2, 1).float())[:, 0].numpy())
    return np.concatenate(out)
def affine_mse(p_va, p_te):
    b, a_ = np.polyfit(p_va, H[va], 1); return xp.mse(a_ + b * p_te, H[te])
T03 = pd.read_csv(f"{OUT}/t03_runs.csv"); T03["variant"] = T03.variant.fillna(""); T09 = pd.read_csv(f"{OUT}/t09_dres1k.csv"); T09["variant"] = T09.variant.fillna("")
rows = []
for st, T in (("A", T03), ("C", T09)):
    for f in (0.01, 0.1):
        for s in range(3):
            r = T[(T.method == "(a) scratch") & (T.variant == "") & (T.frac == f) & (T.seed == s)].iloc[0]; run = xp.res(r.run)
            cf = f"{AR.cache}/{st}_f{f}_s{s}.npz"
            if os.path.exists(cf): z = np.load(cf); pv, pt, dif = z["va"], z["te"], float(z["diff"])
            elif AR.cached_only: continue
            else:
                ma = json.load(open(f"{run}/metrics.json"))["args"]; m = ARCHS[ma.get("arch", "base")](1, drop=ma.get("drop", 0.2)); m.load_state_dict(torch.load(f"{run}/model.pt", map_location="cpu")); m.eval()
                pv, pt = predict(m, va), predict(m, te); dif = float(np.abs(pt - np.load(f"{run}/test_preds.npy").ravel()).max()); np.savez(cf, va=pv, te=pt, diff=dif)
            print(st, f, s, "max|re-predicted - saved test_preds| =", dif, flush=True)
            if dif > AR.maxdiff: print("STOP: re-predicted test predictions differ from saved ones by more than", AR.maxdiff); sys.exit(2)
            if st == "A": P = np.load(f"{EXP}/data/processed/parent13_base_s{s}.npy")[:, 1]; ppv, ppt = P[va], P[te]
            else: z = np.load(f"{EXP}/data/processed/parentMPP_dres1k_s{s}.npz"); ppv, ppt = z["va"], z["te"]
            sc, sca, pa, paa = xp.mse(pt, H[te]), affine_mse(pv, pt), xp.mse(ppt, H[te]), affine_mse(ppv, ppt)
            rows.append(dict(kind="seed", setting=st, frac=f, seed=s, scratch_mse=sc, scratch_recal_mse=sca, parent_mse=pa, parent_recal_mse=paa, gap_before=pa - sc, gap_after=paa - sca,
                             saved_mse=float(r.test_mse), max_abs_pred_diff=dif))
R = pd.DataFrame(rows); S = []
for (st, f), g in R.groupby(["setting", "frac"]):
    cols = ["scratch_mse", "scratch_recal_mse", "parent_mse", "parent_recal_mse", "gap_before", "gap_after"]
    S.append(dict(kind="mean", setting=st, frac=f, n=len(g), **g[cols].mean().to_dict())); S.append(dict(kind="sd", setting=st, frac=f, n=len(g), **g[cols].std(ddof=1).to_dict()))
    S.append(dict(kind="closed", setting=st, frac=f, n=len(g), gap_before=g.gap_before.mean(), gap_after=g.gap_after.mean(), closed_of_mean_gap=1 - g.gap_after.mean() / g.gap_before.mean(),
                  closed_per_seed_min=float((1 - g.gap_after / g.gap_before).min()), closed_per_seed_max=float((1 - g.gap_after / g.gap_before).max())))
O = pd.concat([R, pd.DataFrame(S)], ignore_index=True); O.to_csv(f"{OUT}/c1_calibration{'_partial' if AR.cached_only else ''}.csv", index=False)
pd.set_option("display.width", 250); print(O.round(4).to_string())
