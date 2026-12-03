"""Predictions of all 13 outputs of each Setting A parent (base CNN, 1 kb, pretrained with HSC hidden) for every peak, on CPU.
These are the zero-shot predictions behind Figure 2 (data/processed/parent13_base_s{s}.npy). Writes --out_dir/t02_parent13_base_s{s}.npy
and checks the MPP column against the saved data/processed/parent13_base_s{s}.npy.
Run: PYTHONPATH=src python scripts/t02_parent_heads.py --out_dir .cache/t02_out"""
import argparse, os, numpy as np, torch, torch.nn.functional as F
from data import load_table, CELL_TYPES
from models import ARCHS
a = argparse.ArgumentParser(); a.add_argument("--exp_root", default="final_project_exploration"); a.add_argument("--ms1_root", default="final_project_milestone1"); a.add_argument("--out_dir", required=True)
A = a.parse_args(); os.makedirs(A.out_dir, exist_ok=True); torch.set_num_threads(3)
SEQ = torch.from_numpy(np.load(f"{A.exp_root}/data/processed/seq_idx_uint8.npy"))
coords, Y, split, _ = load_table(data_dir=f"{A.exp_root}/data"); te = split == "test"
for s in range(3):
    m = ARCHS["base"](len(CELL_TYPES)); m.load_state_dict(torch.load(f"{A.ms1_root}/runs/multitask_f1.0_s{s}_noHSC/model.pt", map_location="cpu")); m = m.eval()
    P = []
    with torch.no_grad():
        for i in range(0, len(SEQ), 2048):
            x = F.one_hot(SEQ[i:i + 2048].long(), 5)[..., :4].permute(0, 2, 1).float(); P.append(m(x).numpy())
    P = np.concatenate(P); np.save(f"{A.out_dir}/t02_parent13_base_s{s}.npy", P)
    ref = np.load(f"{A.ms1_root}/data/processed/mpp_ref_test_s{s}.npy").ravel()
    print(s, P.shape, "max |diff| vs cached MPP ref on test:", float(np.abs(P[te, 1] - ref).max()), flush=True)
