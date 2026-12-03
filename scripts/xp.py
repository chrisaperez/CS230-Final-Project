"""Shared helpers for the analysis scripts: data bundle (D), one-hot sequences (seq), Pearson r and MSE, ridge regression with a penalty path
(RidgePath, ridge_select), donor splits (DONOR_SPLITS), per-sample targets (targets), and path handling (paths, res).
EXP_ROOT holds data/ and runs/ of the main experiments, MS1_ROOT holds runs/ of the milestone experiments (see README)."""
import json, time, numpy as np, pandas as pd
from pathlib import Path
from data import load_table, CELL_TYPES
import sys, argparse, os

# ---- path handling ----
EXP, MS1, OUT = os.environ.get("EXP_ROOT", "final_project_exploration"), os.environ.get("MS1_ROOT", "final_project_milestone1"), "results"
def paths():
    """Parse --exp_root/--ms1_root/--out_dir (unknown args are returned in rest) and set the module roots."""
    global EXP, MS1, OUT
    a = argparse.ArgumentParser(); a.add_argument("--exp_root", default=EXP); a.add_argument("--ms1_root", default=MS1); a.add_argument("--out_dir", default=OUT)
    n, rest = a.parse_known_args(); EXP, MS1, OUT = n.exp_root, n.ms1_root, n.out_dir; Path(OUT).mkdir(parents=True, exist_ok=True)
    return EXP, MS1, OUT, rest
def res(p):
    """Map a run path as stored in the result CSVs to its location on disk: '../final_project/...' is under MS1_ROOT, anything else under EXP_ROOT."""
    p = str(p)
    return MS1 + "/" + p[len("../final_project/"):] if p.startswith("../final_project/") else EXP + "/" + p
_D = None
class Bundle: pass

def D():
    global _D
    if _D is None:
        b = Bundle(); b.coords, b.Y, b.split, b.cpm = load_table(data_dir=EXP + "/data")
        b.tr, b.va, b.te = (np.where(b.split == k)[0] for k in ("train", "val", "test"))
        b.hsc, b.mpp = b.Y.HSC.values, b.Y.MPP.values; b.delta = b.hsc - b.mpp
        b.H = [c for c in b.cpm.columns if c.startswith("HSC|")]; b.M = [c for c in b.cpm.columns if c.startswith("MPP|")]
        # 1 Mb genomic blocks for the bootstrap (peaks near each other share noise and biology)
        b.block = pd.factorize(b.coords.chr + ":" + (b.coords.start // 1_000_000).astype(str))[0]
        _D = b
    return _D

def seq(ctx=1000):
    return np.load(EXP + ("/data/processed/seq_idx_uint8.npy" if ctx == 1000 else f"/data/processed/seq_idx_uint8_{ctx}.npy"), mmap_mode="r")

def r(u, v): return float(np.corrcoef(u, v)[0, 1])
def mse(u, v): return float(((u - v) ** 2).mean())
def spearman(u, v):
    from scipy.stats import spearmanr
    return float(spearmanr(u, v)[0])
class RidgePath:
    """Ridge for many targets and many alphas from one eigendecomposition of X'X (features standardised on train).
    Use: rp = RidgePath(Xtr, Ytr); P = rp.predict(Xva, alpha) -> (n, n_targets)."""
    def __init__(self, Xtr, Ytr, standardize=True):
        Xtr = np.asarray(Xtr, np.float32); Ytr = np.asarray(Ytr, np.float64)
        if Ytr.ndim == 1: Ytr = Ytr[:, None]
        self.mu = Xtr.mean(0) if standardize else np.zeros(Xtr.shape[1], np.float32)
        self.sd = (Xtr.std(0) + 1e-6) if standardize else np.ones(Xtr.shape[1], np.float32)
        self.ym = Ytr.mean(0); Z = (Xtr - self.mu) / self.sd
        G = (Z.astype(np.float64).T @ Z.astype(np.float64)); self.w, self.V = np.linalg.eigh(G)  # NUMERICS: Gram in float64; the float32 sgemm Gram is BLAS-build dependent (up to 3e-3 on predictions)
        self.VtXy = self.V.T @ (Z.T.astype(np.float64) @ (Ytr - self.ym)); self.n = len(Xtr)
    def coef(self, alpha): return self.V @ (self.VtXy / (np.maximum(self.w, 0) + alpha)[:, None])
    def predict(self, X, alpha):
        Z = (np.asarray(X, np.float32) - self.mu) / self.sd
        return Z.astype(np.float64) @ self.coef(alpha) + self.ym

def ridge_select(Xtr, Ytr, Xva, Yva, alphas=(10, 100, 1e3, 1e4, 3e4, 1e5, 3e5, 1e6), by="r"):
    """Fit a ridge path, pick alpha per target on validation (by Pearson r or MSE). Returns (RidgePath, best_alphas, val_scores)."""
    rp = RidgePath(Xtr, Ytr); Yva = np.asarray(Yva); Yva = Yva[:, None] if Yva.ndim == 1 else Yva
    S = np.array([[r(p[:, j], Yva[:, j]) if by == "r" else -mse(p[:, j], Yva[:, j]) for j in range(Yva.shape[1])] for p in (rp.predict(Xva, a) for a in alphas)])
    best = S.argmax(0); return rp, [alphas[i] for i in best], S.max(0)
# ---------------- targets for the delta problem (see SPRINT.md, x01-x03) ----------------
DONOR_SPLITS = [(("2596", "4983"), ("6792", "7256")), (("2596", "6792"), ("4983", "7256")), (("2596", "7256"), ("4983", "6792"))]
def targets():
    """dict of per-peak targets: hsc, mpp, delta (raw 7v6), delta_gc (per-sample GC trend removed), and donor-disjoint half deltas
    xA{k}/xB{k} (GC-corrected) and xA{k}_raw/xB{k}_raw for the cross-donor metric D_x; wH{k}/wM{k}: cross-donor WITHIN-type differences (null)."""
    f = Path(EXP + "/data/processed/targets_v1.npz")
    if f.exists(): return dict(np.load(f))
    import lightgbm as lgb
    d = D(); S = d.H + d.M; C = d.cpm[S].values.astype(np.float64); A = C.mean(1)
    gc = np.isin(np.asarray(seq(1000))[:, 250:750], [1, 2]).mean(1); N = C.copy()
    for j in range(C.shape[1]):   # per-sample smooth GC trend of (sample - average), fitted on train chromosomes only
        m = lgb.LGBMRegressor(n_estimators=150, num_leaves=15, min_child_samples=300, learning_rate=0.05, subsample=0.8, subsample_freq=1, verbose=-1, random_state=0)
        m.fit(gc[d.tr, None], (C[:, j] - A)[d.tr]); N[:, j] = C[:, j] - m.predict(gc[:, None])
    don = lambda c: c.split("|")[1].replace("Donor", "")[:4]; dn = np.array([don(c) for c in S]); isH = np.arange(len(S)) < len(d.H)
    T = dict(hsc=d.hsc, mpp=d.mpp, delta=d.delta, delta_gc=N[:, isH].mean(1) - N[:, ~isH].mean(1), gc=gc)
    for k, (a, b) in enumerate(DONOR_SPLITS):
        for M_, suf in ((N, ""), (C, "_raw")):
            for nm, ds in (("A", a), ("B", b)):
                sel = np.isin(dn, ds); T[f"x{nm}{k}{suf}"] = M_[:, sel & isH].mean(1) - M_[:, sel & ~isH].mean(1)
        # null: within-type difference between the two donors of set A, and between the two donors of set B (no biology, disjoint libraries)
        for nm, ds in (("A", a), ("B", b)):
            T[f"wH{nm}{k}"] = N[:, (dn == ds[0]) & isH].mean(1) - N[:, (dn == ds[1]) & isH].mean(1)
            T[f"wM{nm}{k}"] = N[:, (dn == ds[0]) & ~isH].mean(1) - N[:, (dn == ds[1]) & ~isH].mean(1)
    np.savez(f, **T); return T
