"""Cache every filtered peak's 1 kb sequence as uint8 base indices (A,C,G,T,N = 0..4).
Output: data/processed/seq_idx_uint8.npy, shape (n_peaks, SEQ_LEN), row order = load_table() order."""
import numpy as np, time, argparse
from pathlib import Path
from pyfaidx import Fasta
from data import load_table, LUT
_a = argparse.ArgumentParser(); _a.add_argument("ctx", nargs="?", type=int, default=1000); _a.add_argument("--data_dir", default="data", help="holds ref/hg19.fa and processed/"); _a.add_argument("--fasta", default=None, help="default: <data_dir>/ref/hg19.fa"); _args = _a.parse_args()
SEQ_LEN = _args.ctx   # 2000 gives seq_idx_uint8_2000.npy
DD = Path(_args.data_dir)
coords, *_ = load_table(data_dir=DD); fa = Fasta(_args.fasta or str(DD / "ref" / "hg19.fa"), as_raw=True); t = time.time()
out = np.empty((len(coords), SEQ_LEN), np.uint8)
for ch, g in coords.groupby("chr"):
    s = str(fa[ch][:]); n = len(s)
    for i, (a, b) in zip(g.index, zip(g.start.values, g.end.values)):
        lo = (int(a) + int(b)) // 2 - SEQ_LEN // 2
        w = ("N" * max(0, -lo) + s[max(0, lo): lo + SEQ_LEN]).ljust(SEQ_LEN, "N")   # pad both chromosome ends
        out[i] = LUT[np.frombuffer(w.encode(), np.uint8)]
np.save(DD / "processed" / ("seq_idx_uint8.npy" if SEQ_LEN == 1000 else f"seq_idx_uint8_{SEQ_LEN}.npy"), out)
print(out.shape, f"{time.time()-t:.0f}s", "N frac", (out == 4).mean().round(4))
