"""Build sample metadata + normal-hematopoiesis count matrix from GSE74912.

Usage: python src/prepare_counts.py [--data_dir data]
Outputs: data/processed/samples.csv, data/processed/normal_counts.parquet
"""
import re, argparse, pandas as pd
from pathlib import Path

_a = argparse.ArgumentParser(); _a.add_argument("--data_dir", default="data", help="holds raw/ (GEO files); writes processed/"); _args = _a.parse_args()
RAW = Path(_args.data_dir) / "raw"; OUT = Path(_args.data_dir) / "processed"; OUT.mkdir(parents=True, exist_ok=True)

# --- sample metadata from GEO brief text ---
rows, cur = [], None
for line in open(RAW / "gsm_brief.txt"):
    line = line.rstrip("\n")
    if line.startswith("^SAMPLE"):
        cur = {"gsm": line.split("= ")[1]}; rows.append(cur)
    elif line.startswith("!Sample_title"):
        cur["title"] = line.split("= ", 1)[1]
    elif line.startswith("!Sample_characteristics_ch1"):
        k, v = line.split("= ", 1)[1].split(": ", 1); cur[k.strip().replace(" ", "_")] = v
meta = pd.DataFrame(rows)

SHORT = {"hematopoietic stem cell": "HSC", "multipotent progenitor cell": "MPP",
         "lymphoid-primed multipotent progenitor cell": "LMPP", "common myeloid progenitor cell": "CMP",
         "granulocyte macrophage progenitor cell": "GMP", "megakaryocyte erythroid progenitor cell": "MEP",
         "CD14+ monocyte cell": "Mono", "common lymphoid progenitor cell": "CLP",
         "CD71+GPA+ erythroblast cell": "Ery", "CD19+CD20+ B cell": "B", "CD56+ natural killer cell": "NK",
         "CD34+ bone marrow": "CD34_BM", "CD34+ cord blood": "CD34_CB"}
meta["ct"] = meta["cell_type"].map(lambda s: SHORT.get(s, s))

counts = pd.read_csv(RAW / "GSE74912_ATACseq_All_Counts.txt.gz", sep="\t")
cols = [c for c in counts.columns if c not in ("Chr", "Start", "End")]
# count-matrix column names don't always match GEO titles exactly; match on prefix
def match(title):
    hits = [c for c in cols if c == title or c.startswith(title)]
    return hits[0] if len(hits) == 1 else None
meta["count_col"] = meta["title"].map(match)
meta["normal"] = meta["sample_type"].str.contains("primary human blood cell", na=False) & ~meta["title"].str.contains("SU\\d", regex=True)
meta.to_csv(OUT / "samples.csv", index=False)

normal = meta[meta.normal & meta.count_col.notna()]
print(normal.groupby("ct").size().sort_values(ascending=False).to_string())
print("unmatched normal samples:", meta[meta.normal & meta.count_col.isna()].title.tolist())

mat = counts[["Chr", "Start", "End"] + normal.count_col.tolist()]
mat.columns = ["chr", "start", "end"] + [f"{ct}|{t}" for ct, t in zip(normal.ct, normal.title)]
mat.to_parquet(OUT / "normal_counts.parquet", index=False)
print(mat.shape, "peaks x (coords + samples)")
