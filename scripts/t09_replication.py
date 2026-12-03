"""Settings B, C and D: collect the runs of one setting and compare the methods (t03_summary.py does this for Setting A).
Run: PYTHONPATH=src:scripts python scripts/t09_replication.py SETTING, where SETTING is base27 (B), dres1k (C) or ctx4k (D).
Also scores each parent's MPP output on HSC (zero-shot). Output: results/t09_SETTING.csv and results/t09_SETTING_paired.txt.
In D, only the 100% runs used weight averaging (EMA), so compare methods within one fraction, not across fractions."""
import sys, os, json, numpy as np, pandas as pd, torch, torch.nn.functional as F
import xp
EXP, MS1, OUT, _rest = xp.paths()
from data import CELL_TYPES
from models import ARCHS
which = _rest[0]; d = xp.D(); T = xp.targets(); te, va = d.te, d.va; H, M = d.hsc, d.mpp; DG = T["delta_gc"][te]
ctx = 4000 if which == "ctx4k" else 1000; ARCH = "base" if which == "base27" else "dres"; EB = 2048 if ctx <= 2000 else 256
pre = (lambda s: f"runs/multitask_f1.0_s{s}_dres1k_noHSC/model.pt") if which == "dres1k" else (lambda s: f"runs/multitask_f1.0_s{s}_lr27_noHSC/model.pt") if which == "base27" else (lambda s: f"../final_project/runs/multitask_f1.0_s{s}_dres_ctx4k_noHSC/model.pt")
dev = "mps" if torch.backends.mps.is_available() else "cpu"; PAR = {}; rows = []
SEQ = torch.from_numpy(np.load(f"{EXP}/data/processed/seq_idx_uint8.npy" if ctx == 1000 else f"{EXP}/data/processed/seq_idx_uint8_{ctx}.npy"))
for s in range(3):
    cache = f"{EXP}/data/processed/parentMPP_{which}_s{s}.npz"   # read-only input; a cache miss is written under --out_dir, never next to the data
    if not os.path.exists(cache) and os.path.exists(f"{OUT}/parentMPP_{which}_s{s}.npz"): cache = f"{OUT}/parentMPP_{which}_s{s}.npz"
    if not os.path.exists(cache):
        if not os.path.exists(xp.res(pre(s))): continue
        cache = f"{OUT}/parentMPP_{which}_s{s}.npz"
        m = ARCHS[ARCH](len(CELL_TYPES)); m.load_state_dict(torch.load(xp.res(pre(s)), map_location="cpu")); m = m.to(dev).eval(); out = {}
        with torch.no_grad():
            for nm, idx in (("va", va), ("te", te)):
                out[nm] = np.concatenate([m(F.one_hot(SEQ[idx[i:i + EB]].long().to(dev), 5)[..., :4].permute(0, 2, 1).float())[:, 1].cpu().numpy() for i in range(0, len(idx), EB)])
        np.savez(cache, **out); del m
    z = np.load(cache); PAR[s] = z["te"]
    rows.append(dict(method="zero-shot parent", variant="", frac=0.0, seed=s, val_mse=xp.mse(z["va"], H[va]), test_mse=xp.mse(z["te"], H[te]), test_r=xp.r(z["te"], H[te])))
def load(path, label, f, s, variant=""):
    if not os.path.exists(f"{xp.res(path)}/metrics.json"): return
    m = json.load(open(f"{xp.res(path)}/metrics.json")); lg = m["log"]; b = int(np.argmin([l.get("val_sel", l["val_hsc_mse"]) for l in lg])); t = m["test"]
    row = dict(method=label, variant=variant, frac=f, seed=s, val_mse=lg[b]["val_hsc_mse"], test_mse=t["hsc_mse"], test_r=t["hsc_pearson"], best_ep=lg[b]["epoch"], last_ep=lg[-1]["epoch"], ema=m["args"].get("ema"), run=path)
    if s in PAR: p = np.load(f"{xp.res(path)}/test_preds.npy").ravel(); row.update(d_gc=xp.r(p - PAR[s], DG), r_vs_parent=xp.r(p, PAR[s]))
    rows.append(row)
ML = (("scratch", "(a) scratch"), ("finetune", "(b) fine-tune"), ("residual", "(d) residual"), ("probe", "linear probe"))
for s in range(3):
    for f in ((0.01, 0.03, 0.1, 0.3, 1.0) if which == "base27" else (0.01, 0.1, 1.0)):
        for m, lab in ML:
            if which == "base27":
                if m == "scratch": load(f"runs/scratch_f{f}_s{s}_lr27", lab, f, s); load(f"runs/scratch_f{f}_s{s}_lr27ms", lab, f, s, "ms")
                else: load(f"runs/{m}_f{f}_s{s}_P27", lab, f, s)
            elif which == "dres1k":
                load(f"runs/{m}_f{f}_s{s}_dres1k", lab, f, s); load(f"runs/{m}_f{f}_s{s}_dres1k_ms", lab, f, s, "ms")
            else: load(f"../final_project/runs/{m}_f{f}_s{s}_dres_ctx4k" + ("" if f == 1.0 else "_ema0"), lab, f, s)
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/t09_{which}.csv", index=False); pd.set_option("display.width", 250)
g = R.groupby(["method", "variant", "frac"]); tab = pd.DataFrame({c: g[c].mean().round(4).astype(str) + "±" + g[c].std().round(4).astype(str) for c in ("test_mse", "test_r", "val_mse", "d_gc") if c in R}); tab["n"] = g.size()
def paired(a, b, av="", bv=""):
    A = R[(R.method == a) & (R.variant == av)].set_index(["frac", "seed"]).test_mse; B = R[(R.method == b) & (R.variant == bv)]
    if b == "zero-shot parent": B = pd.concat([B.assign(frac=f) for f in (0.01, 0.03, 0.1, 0.3, 1.0)])
    if a == "zero-shot parent": A = pd.concat([R[R.method == a].assign(frac=f) for f in (0.01, 0.03, 0.1, 0.3, 1.0)]).set_index(["frac", "seed"]).test_mse
    D = (A - B.set_index(["frac", "seed"]).test_mse).dropna(); o = []
    for f, x in D.groupby(level=0):
        real = len(x) >= 3 and abs(np.sign(x).sum()) == len(x) and abs(x.mean()) > 2 * x.std()
        o.append(f"{f}: {x.mean():+.4f}±{x.std():.4f} [{','.join(f'{v:+.3f}' for v in x)}] {'REAL' if real else 'noise'}")
    return f"{a}{'/' + av if av else ''} - {b}: " + " | ".join(o)
L = [paired("(b) fine-tune", "(d) residual"), paired("(b) fine-tune", "zero-shot parent"), paired("(d) residual", "zero-shot parent"), paired("linear probe", "zero-shot parent"),
     paired("(b) fine-tune", "(a) scratch"), paired("(d) residual", "(a) scratch"), paired("zero-shot parent", "(a) scratch"), paired("(a) scratch", "(a) scratch", "ms", "")]
RG = pd.read_csv(f"{OUT}/t01_baselines.csv"); RG = RG[RG.method == "6-mer ridge"].assign(variant=""); R = pd.concat([R, RG[["method", "variant", "frac", "seed", "val_mse", "test_mse", "test_r"]]])
L += [paired("zero-shot parent", "6-mer ridge"), paired("(a) scratch", "6-mer ridge")]
txt = tab.to_string() + "\n\nPAIRED test-MSE differences (first minus second)\n" + "\n".join(L); open(f"{OUT}/t09_{which}_paired.txt", "w").write(txt); print(txt)
