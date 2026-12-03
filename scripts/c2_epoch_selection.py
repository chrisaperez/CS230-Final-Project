"""Epoch selection of the adaptation runs (how often early stopping kept the first epoch). Per setting and fraction, for (b) fine-tune, (d) residual and (linear probe):
number of runs with best_ep == 0 (n runs), median best_ep, and r_vs_parent (Pearson r of the run's test predictions with the zero-shot parent's): median, min, max over the runs.
best_ep = epoch of the entry of metrics.json 'log' with minimal val_sel (columns of the result CSVs). Settings: A results/t03_runs.csv (variant ''), B/C/D results/t09_*.csv.
Output: results/c2_epoch_selection.csv.  Run: python scripts/c2_epoch_selection.py [--out_dir DIR]"""
import numpy as np, pandas as pd, argparse
a = argparse.ArgumentParser(); a.add_argument("--out_dir", default="results"); OUT = a.parse_args().out_dir
SRC = {"A": "t03_runs.csv", "B": "t09_base27.csv", "C": "t09_dres1k.csv", "D": "t09_ctx4k.csv"}; rows = []
for st, f in SRC.items():
    T = pd.read_csv(f"{OUT}/{f}"); T["variant"] = T.variant.fillna("")
    for m in ("(b) fine-tune", "(d) residual", "linear probe"):
        for fr, g in T[(T.method == m) & (T.variant == "") & (T.frac > 0)].groupby("frac"):
            rows.append(dict(setting=st, method=m, frac=fr, n_runs=len(g), n_best_ep0=int((g.best_ep == 0).sum()), median_best_ep=float(g.best_ep.median()), max_best_ep=int(g.best_ep.max()),
                             median_last_ep=float(g.last_ep.median()), r_vs_parent_median=float(g.r_vs_parent.median()), r_vs_parent_min=float(g.r_vs_parent.min()), r_vs_parent_max=float(g.r_vs_parent.max())))
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/c2_epoch_selection.csv", index=False); pd.set_option("display.width", 220); print(R.round(5).to_string())
