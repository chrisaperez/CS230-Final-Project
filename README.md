# Transfer from a parent cell type for HSC chromatin accessibility

CS 230 final project. Convolutional networks predict chromatin accessibility of human
hematopoietic stem cells (HSCs), as log(1 + CPM) of ATAC-seq counts per peak, from 1 kb of DNA
sequence (4 kb in one setting). The study asks how much a model of the parent cell type, the
multipotent progenitor (MPP), helps when only 1% to 100% of the training peaks have HSC labels.
The report is `report/main.pdf`.

## Layout

| Path | Contents |
|---|---|
| `report/` | `main.tex`, `references.bib`, the course style file, `main.pdf` |
| `report/generated/` | tables and number macros written by the scripts; every number in the text comes from here |
| `report/figures/` | figures written by the scripts |
| `src/` | data preparation (`prepare_counts.py`, `cache_onehot.py`, `data.py`, `kmer.py` for the 6-mer ridge features), networks (`models.py`), training (`train.py`) |
| `scripts/` | analysis: most scripts read run outputs and write a file in `results/`; `make_report_assets.py` writes `report/generated/` and `report/figures/` (see "What each script makes") |
| `results/` | the analysis outputs the report uses (CSV, text and JSON summaries; saved predictions of the ridge baseline and of the CMP zero-shot head) |

## Setup

Python 3.11:

```
pip install -r requirements.txt
```

The report builds with [Tectonic](https://tectonic-typesetting.github.io):

```
tectonic report/main.tex
```

## Data

Corces et al. (2016), GEO accession GSE74912 (hg19). NCBI places no restrictions on the use of
GEO data, and the record states no license of its own; the UCSC hg19 sequence is freely available
for public use.

1. From GEO, save `GSE74912_ATACseq_All_Counts.txt.gz` and the series' sample records in GEO's
   brief text format as `data/raw/gsm_brief.txt`. From UCSC, save `hg19.fa` as `data/ref/hg19.fa`.
2. Build the count table and the sequence caches:

```
python src/prepare_counts.py --data_dir data
PYTHONPATH=src python src/cache_onehot.py 1000 --data_dir data
PYTHONPATH=src python src/cache_onehot.py 4000 --data_dir data
PYTHONPATH=src python src/kmer.py --data_dir data
```

## Training

`src/train.py` trains one network per call; `--mode` is one of `multitask`, `scratch`, `probe`,
`residual` and `finetune`. The parent is a multitask network with the HSC loss masked:

```
PYTHONPATH=src python src/train.py --mode multitask --drop_hsc --frac 1.0 --seed 0 --data_dir data --runs_dir runs
PYTHONPATH=src python src/train.py --mode residual --frac 0.01 --seed 0 --data_dir data --runs_dir runs \
    --pretrained runs/multitask_f1.0_s0_noHSC/model.pt
```

The settings and their hyperparameters are listed in Appendix A.4 of the report; the `run`
columns of `results/t03_runs.csv` and `results/t09_*.csv` name every run behind each number.

## Regenerating the tables, figures and numbers

The run outputs (about 8 GB) and the processed data (about 24 GB) are not in this repository.
The scripts find them through two folders: `EXP_ROOT` holds `data/` (processed data) and `runs/`
of the main experiments, and `MS1_ROOT` holds `runs/` of the first (milestone) experiments. The
replication and check runs go in `runs/` at the repository root. Then, from the repository root:

```
EXP_ROOT=/path/to/exp MS1_ROOT=/path/to/ms1 PYTHONPATH=src:scripts python scripts/make_report_assets.py
EXP_ROOT=/path/to/exp MS1_ROOT=/path/to/ms1 PYTHONPATH=src:scripts python scripts/fig4_labels_curves.py
tectonic report/main.tex
```

`make_report_assets.py` rewrites `report/generated/` and Figures 1–3 in `report/figures/`, and
`fig4_labels_curves.py` draws Figure 4; with the original run outputs the files come out
byte-identical.

## What each script makes

The analysis scripts are in `scripts/`. Run them from the repository root with
`PYTHONPATH=src:scripts` and the two folders above set.

| Script | Output | Used in the report for |
|---|---|---|
| `t01_baselines.py` | `results/t01_baselines.csv`, `results/t01_preds/` | 6-mer ridge (Table 1) and simple baselines (Section 5.1) |
| `t02_parent_heads.py` | the parent's predictions for all 13 cell types, checked against the saved copy | Figure 3 |
| `t03_summary.py` | `results/t03_runs.csv`, `t03_paired.txt`, `t03_donor.csv` | Setting A (Table 1, Figure 1); donor hold-out (Appendix A.5) |
| `t04_checks.py` | `results/t04_checks.json` | sample counts and label reliability (Section 3); size of the HSC − MPP signal (Section 5.4) |
| `t05_donor_baselines.py` | `results/t05_donor_baselines.csv` | baselines for the donor hold-out (Appendix A.5) |
| `t07_error_bins.py` | `results/t07_error_bins.csv` (Setting A); with `--setting C`, `t07_error_bins_dres1k.csv` | error by group of test peaks (Figure 2) |
| `t09_replication.py` | `results/t09_<setting>.csv`, `t09_<setting>_paired.txt` | Settings B, C and D (Table 1, Figure 1) |
| `t10_bootstrap.py` | `results/t10_bootstrap.csv` | block bootstrap for Setting A; `g5_bootstrap.py` checks its Setting A rows against it |
| `t11_affine_parent.py` | `results/t11_affine_parent.csv` | recalibrated parent fitted on validation peaks (Setting D, Table 2) |
| `g5_bootstrap.py` | `results/g5_bootstrap_v2.csv` | paired comparisons and their labels: real, no measurable difference, inconclusive (Table 1 and the text) |
| `g5b_adapted_vs_ridge.py` | `results/g5b_adapted_vs_ridge.csv` | the probe, (d) and (b) against the ridge at 100% labels (Section 5.4, Appendix A.2) |
| `g6_val_mirror.py` | `results/g6_val_mirror_v2.csv` | the same comparisons on validation (Table 2) |
| `g13_analysis.py` | `results/g13_*`, `report/generated/table3_replication.tex`, `macros_g13.tex` | CMP → GMP replication (Section 5.2, Table 4) |
| `g13r_recal.py` | `results/g13r_*`, `report/generated/table_g13r.tex`, `macros_g13r.tex` | recalibration control for CMP → GMP (Table 5) |
| `c1_calibration.py` | `results/c1_calibration.csv` | calibration control: rescale the parent and scratch on validation (Section 5.2) |
| `c2_epoch_selection.py` | `results/c2_epoch_selection.csv` | how often early stopping kept the first epoch (Section 5.1) |
| `d_recal_labelmatched.py` | `results/d_recal_labelmatched.csv` | recalibrated parent fitted on the labelled training peaks (Setting D, Table 1) |
| `r_parent_child_train.py` | `report/generated/macros_rtrain.tex` | correlation of MPP and HSC on training peaks (Abstract, Sections 1 and 5.2) |
| `run_g4_ra.sh`, `compare_results.py` | reruns the Table 1 scripts, then `results/g4_ra_comparison.txt` | reproduction check (Appendix A.10) |
| `fig4_labels_curves.py` | `report/figures/fig4_labels_curves.pdf` | HSC and MPP labels, and training curves at 1% labels (Figure 4) |
| `make_report_assets.py` | `report/generated/`, `report/figures/` | all other tables, figures and numbers |
| `xp.py` | none | shared helpers |

Some file names do not follow the report's numbering: `fig3_error_bins.pdf` is Figure 2,
`fig2_parent_identity.pdf` is Figure 3, `table2_explored.tex` is Table 3 and
`table3_replication.tex` is Table 4.

`results/g4_untrained_composition.txt` and `results/test_use_counts.md` are saved logs that
`make_report_assets.py` reads; no script here writes them.
