"""Figure 4 of the report (appendix): the HSC and MPP labels, and training curves at 1% labels.
Left: HSC label against MPP label, log(1 + CPM), on the training peaks.
Right: Setting A, 1% labels, 3 seeds: validation MSE after each training epoch, minus the validation MSE of the
zero-shot parent of the same seed. The runs are the plain-recipe rows of results/t03_runs.csv.
Run: PYTHONPATH=src:scripts python scripts/fig4_labels_curves.py   (writes report/figures/fig4_labels_curves.pdf)"""
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import xp

EXP, MS1, OUT, _rest = xp.paths()
FIG = "report/figures"

# Same style and colours as the other figures (make_report_assets.py).
OI = dict(blue="#0072B2", orange="#E69F00", green="#009E73", pink="#CC79A7", verm="#D55E00", black="#000000")
plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "font.family": "DejaVu Sans", "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.5, "legend.frameon": False})
METHODS = [("(a) scratch", OI["blue"], "o", "scratch CNN"),
           ("linear probe", OI["pink"], "v", "linear probe"),
           ("(d) residual", OI["orange"], "D", "(d) frozen parent + residual CNN"),
           ("(b) fine-tune", OI["green"], "^", "(b) fine-tuned parent")]

# Left panel: the labels of the training peaks.
d = xp.D()
mpp, hsc = d.mpp[d.tr], d.hsc[d.tr]
print(f"training peaks: {len(d.tr)}; r(MPP, HSC) = {xp.r(mpp, hsc):.4f}")

# Right panel: validation MSE per epoch of each 1% run in Setting A, minus the zero-shot parent of the same seed.
R = pd.read_csv(f"{OUT}/t03_runs.csv")
R["variant"] = R.variant.fillna("")
parent_val = R[R.method == "zero-shot parent"].set_index("seed").val_mse
curves = {}
for method, *_ in METHODS:
    for s in range(3):
        row = R[(R.method == method) & (R.variant == "") & np.isclose(R.frac, 0.01) & (R.seed == s)]
        assert len(row) == 1, (method, s, len(row))
        log = json.load(open(xp.res(row.run.iloc[0]) + "/metrics.json"))["log"]
        epochs = np.array([e["epoch"] + 1 for e in log])          # epoch 0 in the log is the first training epoch
        curves[(method, s)] = (epochs, np.array([e["val_hsc_mse"] for e in log]) - parent_val[s])
        print(f"{method:14s} seed {s}: {len(log)} epochs, lowest at epoch {epochs[np.argmin(curves[(method, s)][1])]}, "
              f"min difference from parent {curves[(method, s)][1].min():+.4f}")

fig, (left, right) = plt.subplots(1, 2, figsize=(5.8, 2.6), gridspec_kw=dict(width_ratios=[1, 1.3]))

lo, hi = float(min(mpp.min(), hsc.min())), float(max(mpp.max(), hsc.max()))
left.hexbin(mpp, hsc, gridsize=60, bins="log", cmap="Greys", mincnt=1, linewidths=0, extent=(lo, hi, lo, hi))
left.plot([lo, hi], [lo, hi], color=OI["verm"], lw=0.8, ls="--")   # y = x
left.set_xlim(lo, hi); left.set_ylim(lo, hi); left.set_aspect("equal"); left.grid(False)
left.set_xlabel("MPP label (log(1+CPM))"); left.set_ylabel("HSC label (log(1+CPM))")
left.set_title("Training peaks", fontsize=7.5)

for method, colour, marker, _label in METHODS:
    for s in range(3):
        epochs, diff = curves[(method, s)]
        right.plot(epochs, diff, color=colour, marker=marker, ms=2.6, lw=0.9, mec="white", mew=0.3, zorder=3)
right.axhline(0, color=OI["black"], lw=1.0, ls="--", zorder=2)
right.set_xlim(0.5, 12.5); right.set_xticks(range(1, 13)); right.set_ylim(-0.02, 0.13)
right.set_xlabel("Training epoch"); right.set_ylabel("Validation MSE minus\nzero-shot parent (same seed)")
right.set_title("Setting A, 1% labels, 3 seeds", fontsize=7.5)

handles = [Line2D([], [], color=OI["black"], ls="--", lw=1.0, label="zero-shot parent")]
handles += [Line2D([], [], color=c, marker=m, ms=3.6, lw=0.9, mec="white", mew=0.3, label=lab) for _, c, m, lab in METHODS]
fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 0.0), columnspacing=1.4)
fig.tight_layout(pad=0.6, w_pad=1.2, rect=(0, 0.14, 1, 1))
fig.savefig(f"{FIG}/fig4_labels_curves.pdf", metadata={"CreationDate": None, "Creator": None, "Producer": None})
print(f"wrote {FIG}/fig4_labels_curves.pdf")
