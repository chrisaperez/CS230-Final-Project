"""Collect every valid base/1 kb run (old: ../final_project/runs, new: ./runs) + baselines into results/t03_runs.csv,
then print mean±sd tables and paired-by-seed comparisons. Rule (pre-registered): a difference is 'real' only if all seeds agree in sign
and |mean diff| > 2 x sd of the paired differences."""
import json, glob, re, os, numpy as np, pandas as pd
import xp
EXP, MS1, OUT, _rest = xp.paths()
d = xp.D(); T = xp.targets(); te = d.te; H, M = d.hsc, d.mpp
PAR = [np.load(f"{EXP}/data/processed/parent13_base_s{s}.npy")[te, 1] for s in range(3)]
DR, DG = (H - M)[te], T["delta_gc"][te]
rows = []
def load(path, label, f, s, variant=""):
    mj = f"{xp.res(path)}/metrics.json"
    if not os.path.exists(mj): return
    m = json.load(open(mj)); lg = m["log"]; vs = [l.get("val_sel", l["val_hsc_mse"]) for l in lg]; b = int(np.argmin(vs)); t = m["test"]
    row = dict(method=label, variant=variant, frac=f, seed=s, val_mse=lg[b]["val_hsc_mse"], test_mse=t["hsc_mse"], test_r=t["hsc_pearson"], best_ep=lg[b]["epoch"], last_ep=lg[-1]["epoch"], run=path)
    pp = f"{xp.res(path)}/test_preds.npy"
    if os.path.exists(pp) and "_d" not in variant and variant != "tMPP":
        p = np.load(pp).ravel(); row.update(d_raw=xp.r(p - PAR[s], DR), d_gc=xp.r(p - PAR[s], DG), r_vs_parent=xp.r(p, PAR[s]))
    rows.append(row)
O, N = "../final_project/runs", "runs"; FR = (0.01, 0.03, 0.1, 0.3, 1.0)
for s in range(3):
    pp = "" if s == 0 else "_pp"
    for f in FR:
        load(f"{O}/scratch_f{f}_s{s}", "(a) scratch", f, s); load(f"{O}/finetune_f{f}_s{s}{pp}", "(b) fine-tune", f, s); load(f"{O}/residual_f{f}_s{s}{pp}", "(d) residual", f, s)
        load(f"{N}/probe_f{f}_s{s}", "linear probe", f, s)
        for m, lab in (("scratch", "(a) scratch"), ("finetune", "(b) fine-tune"), ("residual", "(d) residual")):
            for v in ("ms", "lrlo", "lrhi", "fbn", "pCMP", "pMono", "lr9", "lr9ms", "lr27", "lr27ms"): load(f"{N}/{m}_f{f}_s{s}_{v}", lab, f, s, v)
    load(f"{N}/scratch_f1.0_s{s}_tMPP", "MPP-only parent, zero-shot", 0, s, "tMPP")
    for k in "AB":
        for m, lab in (("scratch", "(a) scratch"), ("finetune", "(b) fine-tune"), ("residual", "(d) residual")): load(f"{N}/{m}_f1.0_s{s}_d{k}{s}", lab, 1.0, s, f"d{k}")
B = pd.read_csv(f"{OUT}/t01_baselines.csv")
for _, b in B.iterrows():
    if b.frac > 0 or b.method == "zero-shot head: MPP":
        row = dict(method={"zero-shot head: MPP": "zero-shot parent"}.get(b.method, b.method), variant="", frac=b.frac, seed=int(b.seed), val_mse=b.val_mse, test_mse=b.test_mse, test_r=b.test_r)
        if b.method == "6-mer ridge":
            p = np.load(f"{OUT}/t01_preds/ridge6_f{b.frac}_s{int(b.seed)}.npy"); row.update(d_raw=xp.r(p - PAR[int(b.seed)], DR), d_gc=xp.r(p - PAR[int(b.seed)], DG))
        rows.append(row)
R = pd.DataFrame(rows)
# tuned scratch: per fraction, the (lr, budget) cell with the best MEAN VALIDATION MSE over seeds (needs all 3 seeds)
S = R[(R.method == "(a) scratch") & R.variant.isin(["", "ms", "lr9", "lr9ms", "lr27", "lr27ms"])]; PICK = {}
for f, g in S.groupby("frac"):
    v = g.groupby("variant").val_mse.agg(["mean", "size"]); v = v[v["size"] >= 3]["mean"]; PICK[f] = (v.idxmin(), v.round(4).to_dict())
    R = pd.concat([R, g[g.variant == v.idxmin()].assign(method="(a) scratch, tuned", variant="", picked=v.idxmin())])
R.to_csv(f"{OUT}/t03_runs.csv", index=False)
pd.set_option("display.width", 250)
def tab(df, cols=("test_mse", "test_r", "val_mse", "d_gc")):
    g = df.groupby(["method", "variant", "frac"]); out = pd.DataFrame({c: g[c].mean().round(4).astype(str) + "±" + g[c].std().round(4).astype(str) for c in cols}); out["n"] = g.size(); return out
print(tab(R).to_string())
def paired(a, b, col="test_mse"):
    """a, b = (method, variant); returns per-fraction paired differences a - b"""
    A = R[(R.method == a[0]) & (R.variant == a[1])].set_index(["frac", "seed"])[col]; Bq = R[(R.method == b[0]) & (R.variant == b[1])]
    if b[0] == "zero-shot parent": Bq = pd.concat([Bq.assign(frac=f) for f in FR])
    if a[1] == "tMPP": Bq = R[R.method == b[0]]; A = R[(R.method == a[0])].set_index(["frac", "seed"])[col]
    if a[0] == "zero-shot parent": A = pd.concat([R[R.method == a[0]].assign(frac=f) for f in FR]).set_index(["frac", "seed"])[col]
    Bq = Bq.set_index(["frac", "seed"])[col]; D = (A - Bq).dropna(); out = []
    for f, g in D.groupby(level=0):
        if len(g) < 2: out.append(f"{f}: {g.mean():+.4f} (n={len(g)})"); continue
        real = (np.sign(g).abs().sum() == len(g)) and (abs(np.sign(g).sum()) == len(g)) and abs(g.mean()) > 2 * g.std()
        out.append(f"{f}: {g.mean():+.4f}±{g.std():.4f} [{','.join(f'{x:+.3f}' for x in g)}] {'REAL' if real and len(g) >= 3 else 'noise'}")
    return " | ".join(out)
C = [(("(b) fine-tune", ""), ("(d) residual", "")), (("(b) fine-tune", ""), ("zero-shot parent", "")), (("(d) residual", ""), ("zero-shot parent", "")), (("linear probe", ""), ("zero-shot parent", "")),
     (("(d) residual", ""), ("(a) scratch", "")), (("zero-shot parent", ""), ("(a) scratch", "")) , (("(a) scratch", "ms"), ("(a) scratch", "")), (("(d) residual", ""), ("(a) scratch", "ms")),
     (("(b) fine-tune", "ms"), ("(b) fine-tune", "")), (("(d) residual", "ms"), ("(d) residual", "")), (("(d) residual", "fbn"), ("(d) residual", "")),
     (("(a) scratch", ""), ("6-mer ridge", "")), (("(d) residual", ""), ("6-mer ridge", "")), (("(d) residual", "pMono"), ("(d) residual", "")), (("(b) fine-tune", "pMono"), ("(b) fine-tune", "")),
     (("(d) residual", "pCMP"), ("(d) residual", "")), (("(b) fine-tune", "pCMP"), ("(b) fine-tune", "")), (("(b) fine-tune", "dA"), ("(d) residual", "dA")), (("(d) residual", "dA"), ("(a) scratch", "dA")), (("(b) fine-tune", "dB"), ("(d) residual", "dB")), (("(d) residual", "dB"), ("(a) scratch", "dB"))]
C += [(("(a) scratch, tuned", ""), ("(a) scratch", "")), (("(d) residual", ""), ("(a) scratch, tuned", "")), (("(b) fine-tune", ""), ("(a) scratch, tuned", "")), (("zero-shot parent", ""), ("(a) scratch, tuned", "")), (("(a) scratch, tuned", ""), ("6-mer ridge", "")), (("zero-shot parent", ""), ("6-mer ridge", "")),
      (("MPP-only parent, zero-shot", "tMPP"), ("zero-shot parent", ""))]
L = ["PAIRED DIFFERENCES in test MSE (first minus second; negative = first is better)"]
for a, b in C:
    try: L.append(f"{a[0]}{'/' + a[1] if a[1] else ''}  -  {b[0]}{'/' + b[1] if b[1] else ''}:  {paired(a, b)}")
    except Exception as e: L.append(f"{a} - {b}: n/a ({e})")
L.append("TUNED SCRATCH: picked variant per fraction by mean val MSE ('' = lr 3e-4 standard): " + str(PICK))
# Donor hold-out: one row per split (train HSC label = 2 donors, test HSC label = the other 2). Splits share donors with each other, so the 6 rows are not independent.
DB = pd.read_csv(f"{OUT}/t05_donor_baselines.csv"); DT = DB[DB.split != "full"].pivot(index="split", columns="method", values="test_mse")
for m in ("(a) scratch", "(b) fine-tune", "(d) residual"):
    q = R[(R.method == m) & R.variant.isin(["dA", "dB"])]; DT[m] = pd.Series({f"{v}{s}": x for v, s, x in zip(q.variant, q.seed, q.test_mse)})
if DT["(d) residual"].notna().any():
    DT.to_csv(f"{OUT}/t03_donor.csv"); L.append("DONOR HOLD-OUT test MSE per split:\n" + DT.round(4).to_string())
    for a, b in (("(b) fine-tune", "(d) residual"), ("(d) residual", "zero-shot parent"), ("(b) fine-tune", "zero-shot parent"), ("(a) scratch", "zero-shot parent"), ("(a) scratch", "6-mer ridge"), ("zero-shot parent", "6-mer ridge")):
        g = (DT[a] - DT[b]).dropna(); L.append(f"  donor: {a} - {b}: {g.mean():+.4f}±{g.std():.4f}  same sign in {int(max((g > 0).sum(), (g < 0).sum()))}/{len(g)} splits")
open(f"{OUT}/t03_paired.txt", "w").write("\n".join(L) + "\n\n" + tab(R).to_string()); print("\n".join(L))
