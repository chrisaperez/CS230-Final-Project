"""Load the peaks and their labels. A peak's label for a cell type is log(1 + CPM), averaged over that cell type's samples.
Peaks are split by chromosome: TEST and VAL below, and the rest is train.
PeakDataset reads DNA from the genome file (train.py does not use it; it reads the cached sequences)."""
import numpy as np, pandas as pd, torch
from pathlib import Path
from pyfaidx import Fasta
TEST, VAL = {"chr1", "chr8", "chr21"}, {"chr9", "chr18"}
SEQ_LEN = 1000          # 500bp peak + 250bp flank each side
CELL_TYPES = ["HSC", "MPP", "LMPP", "CMP", "GMP", "MEP", "Mono", "CLP", "B", "NK", "CD4+ T cell", "CD8+ T cell", "Ery"]
LUT = np.zeros(256, dtype=np.int64) + 4
for i, b in enumerate(b"ACGT"): LUT[b] = i; LUT[b + 32] = i

def load_table(min_mean_cpm=1.0, data_dir="data"):
    m = pd.read_parquet(Path(data_dir) / "processed" / "normal_counts.parquet")
    m = m[m.chr.str.match(r"^chr[\dX]+$")]
    X = m.iloc[:, 3:]; cpm = np.log1p(X / X.sum(0) * 1e6)
    Y = pd.DataFrame({ct: cpm[[c for c in cpm.columns if c.startswith(ct + "|")]].mean(1) for ct in CELL_TYPES})
    keep = (np.expm1(Y).mean(1) >= min_mean_cpm).values      # drop near-empty peaks
    split = np.where(m.chr.isin(TEST), "test", np.where(m.chr.isin(VAL), "val", "train"))
    return m[["chr", "start", "end"]][keep].reset_index(drop=True), Y[keep].reset_index(drop=True), split[keep], cpm[keep].reset_index(drop=True)

class PeakDataset(torch.utils.data.Dataset):
    def __init__(self, coords, Y, fasta="data/ref/hg19.fa", rc_aug=False):
        self.c, self.Y, self.fasta, self.rc = coords.values, Y.values.astype(np.float32), fasta, rc_aug
        self.fa = None  # opened lazily per DataLoader worker
    def __len__(self): return len(self.c)
    def __getitem__(self, i):
        if self.fa is None: self.fa = Fasta(self.fasta, as_raw=True)
        ch, s, e = self.c[i]; mid = (int(s) + int(e)) // 2
        seq = self.fa[ch][max(0, mid - SEQ_LEN // 2): mid + SEQ_LEN // 2].ljust(SEQ_LEN, "N")
        idx = LUT[np.frombuffer(seq.encode(), dtype=np.uint8)]
        x = np.zeros((5, SEQ_LEN), np.float32); x[idx, np.arange(SEQ_LEN)] = 1; x = x[:4]
        if self.rc and np.random.rand() < 0.5: x = x[::-1, ::-1].copy()
        return torch.from_numpy(x), torch.from_numpy(self.Y[i])
