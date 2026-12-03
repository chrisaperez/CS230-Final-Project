"""6-mer features for the ridge baseline: frequencies of canonical k-mers (a k-mer and its reverse complement share one column)
in the central 500 bp of each 1 kb window. Writes <data_dir>/processed/feat_k6_c500.npy, shape (n_peaks, 2080), float32.
Run: PYTHONPATH=src python src/kmer.py --data_dir data"""
import argparse
import numpy as np


def kmer_counts(S, k, chunk=4000):
    """Canonical k-mer counts (both strands summed) for uint8 base-index sequences S (n, L), A,C,G,T,N = 0..4.
    k-mers containing N are dropped; palindromic k-mers are counted once."""
    idx = np.arange(4 ** k); rc = np.zeros_like(idx)
    for j in range(k): rc += (3 - ((idx // 4 ** j) % 4)) * 4 ** (k - 1 - j)   # reverse complement of every k-mer code
    can = idx <= rc; n, L = S.shape; m = L - k + 1; out = np.zeros((n, int(can.sum())), np.float32)
    for i in range(0, n, chunk):
        s = np.asarray(S[i:i + chunk]).astype(np.int64); code = np.zeros((len(s), m), np.int64); ok = np.ones((len(s), m), bool)
        for j in range(k): code = code * 4 + np.minimum(s[:, j:j + m], 3); ok &= s[:, j:j + m] < 4
        flat = (np.arange(len(s))[:, None] * 4 ** k + code)[ok]
        c = np.bincount(flat, minlength=len(s) * 4 ** k).reshape(len(s), 4 ** k).astype(np.float32)
        c = c + c[:, rc]; c[:, idx == rc] /= 2; out[i:i + chunk] = c[:, can]
    return out


def central_kmer_freqs(S, k=6, half=250):
    """k-mer frequencies in the central 2 * half bp of each sequence."""
    c = S.shape[1] // 2; cnt = kmer_counts(S[:, c - half:c + half], k)
    return cnt / np.maximum(cnt.sum(1, keepdims=True), 1)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--data_dir", default="data"); A = a.parse_args()
    S = np.load(f"{A.data_dir}/processed/seq_idx_uint8.npy", mmap_mode="r")
    np.save(f"{A.data_dir}/processed/feat_k6_c500.npy", central_kmer_freqs(S).astype(np.float32))
