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
| `scripts/` | analysis: each script reads run outputs and writes a file in `results/`; `make_report_assets.py` writes `report/generated/` and `report/figures/` |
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
tectonic report/main.tex
```

`make_report_assets.py` rewrites `report/generated/` and `report/figures/`; with the original run
outputs the files come out byte-identical.
