"""python src/train.py --mode {scratch,multitask,finetune,residual,probe} [--frac 0.1] [--epochs 5]
scratch:   HSC-only CNN.        multitask: all 13 cell types, one head each (also the pretrain for finetune/residual)
finetune:  load multitask ckpt, train HSC head + tower.   residual: frozen multitask MPP head + delta CNN.
probe:     frozen multitask trunk, only a new last layer is trained.
--frac subsamples HSC training peaks (learning-curve x-axis).
Sequences come from data/processed/seq_idx_uint8.npy (src/cache_onehot.py); one-hot happens on device."""
import argparse, json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
from data import load_table, CELL_TYPES
import copy
from models import ConvTower, Residual, ARCHS

a = argparse.ArgumentParser()
a.add_argument("--mode", required=True, choices=["scratch", "multitask", "finetune", "residual", "probe"])
a.add_argument("--frac", type=float, default=1.0); a.add_argument("--epochs", type=int, default=5)
a.add_argument("--bs", type=int, default=256); a.add_argument("--lr", type=float, default=3e-4)
a.add_argument("--seed", type=int, default=0); a.add_argument("--max_train", type=int, default=0)
a.add_argument("--patience", type=int, default=3)
a.add_argument("--pretrained", default=None, help="default: <runs_dir>/multitask_f1.0_s0_noHSC/model.pt")
a.add_argument("--tag", default="")
a.add_argument("--ctx", type=int, default=1000, help="sequence window (needs cache_onehot.py <ctx>)"); a.add_argument("--drop", type=float, default=0.2); a.add_argument("--shift", type=int, default=0, help="random +-shift (bp) augmentation, N-padded")
a.add_argument("--arch", default="base", choices=list(ARCHS)); a.add_argument("--wd", type=float, default=0.0); a.add_argument("--ema", type=float, default=0.0, help="EMA decay of weights, e.g. 0.998 (0=off)")
a.add_argument("--hsc_samples", type=int, default=0, help="train on the mean of k randomly chosen HSC samples (all peaks); test on the mean of the other HSC samples")
a.add_argument("--drop_hsc", action="store_true", help="multitask: mask the HSC loss (clean pretrain for finetune/residual); alias of --drop_ct HSC")
a.add_argument("--child", default="HSC", choices=CELL_TYPES, help="cell type used as the target for training, validation selection and test metrics (any mode); excludes --target/--hsc_samples/--hsc_donors")
a.add_argument("--drop_ct", default=None, choices=CELL_TYPES, help="multitask: mask this cell type's loss (clean pretrain for a child other than HSC)")
# --- further options (all off / default when not given) ---
a.add_argument("--parent", default="MPP", help="which pretrained head is the parent for finetune/residual/probe")
a.add_argument("--target", default="HSC", help="scratch only: train/select on this cell type; test metrics are still vs HSC (zero-shot use of e.g. an MPP-only model)")
a.add_argument("--hsc_donors", default="", help="comma list of donor ids: train/select on the mean of HSC samples from these donors, test on the mean of the other donors' HSC samples")
a.add_argument("--min_steps", type=int, default=0, help="raise the epoch count so that at least this many updates are possible; evaluate about every 100 steps; patience counts evaluations")
a.add_argument("--freeze_bn", action="store_true", help="residual: keep the frozen parent in eval mode (no BatchNorm-statistics drift, no dropout in the parent)")
a.add_argument("--data_dir", default="data", help="root holding processed/ (peak table, sequence caches)"); a.add_argument("--runs_dir", default="runs", help="output root; each run goes to <runs_dir>/<mode>_f<frac>_s<seed><tag>")
a.add_argument("--shuffle_labels", action="store_true", help="control: permute the training targets among the training peaks (after the --frac subset is drawn); val/test targets untouched")
args = a.parse_args()
if args.pretrained is None: args.pretrained = str(Path(args.runs_dir) / "multitask_f1.0_s0_noHSC" / "model.pt")
if args.drop_hsc: assert args.drop_ct in (None, "HSC"), "--drop_hsc is an alias of --drop_ct HSC"; args.drop_ct = "HSC"
if args.child != "HSC": assert args.target == "HSC" and not args.hsc_samples and not args.hsc_donors, "--child excludes --target/--hsc_samples/--hsc_donors"
if args.child != "HSC" and args.mode in ("finetune", "probe", "residual"):   # pretrain guard: the parent checkpoint must not have seen the child's labels
    _mj = Path(args.pretrained).parent / "metrics.json"
    if not _mj.is_file() or json.load(open(_mj)).get("args", {}).get("drop_ct") != args.child:
        raise SystemExit(f"pretrain guard: {args.pretrained} was not trained with --drop_ct {args.child} (need {_mj} with args.drop_ct == {args.child!r})")
EMBARGO = args.child != "HSC" or args.drop_ct not in (None, "HSC")   # test metrics go to metrics.json only, never to stdout
torch.manual_seed(args.seed); np.random.seed(args.seed)
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

coords, Y, split, CPM = load_table(data_dir=args.data_dir)
SEQ = torch.from_numpy(np.load(Path(args.data_dir) / "processed" / ("seq_idx_uint8.npy" if args.ctx == 1000 else f"seq_idx_uint8_{args.ctx}.npy"))).to(dev)        # (N, L) uint8
assert len(SEQ) == len(Y)
hsc, mpp = CELL_TYPES.index("HSC"), CELL_TYPES.index("MPP")
chi = CELL_TYPES.index(args.child)                  # output column of the child cell type in multitask mode
multi = args.mode == "multitask"
YT = torch.tensor((Y.values if multi else Y[[args.child]].values), dtype=torch.float32, device=dev)
# Y_HSC = child labels (HSC by default); Y_MPP = the delta baseline: MPP for child HSC (as always), the --parent labels for any other child
Y_HSC, Y_MPP = Y[args.child].values, (Y.MPP.values if args.child == "HSC" else Y[args.parent].values)
Y_HSC_TR = Y_HSC                      # target used for training/val selection
if args.hsc_samples:
    cols = [c for c in CPM.columns if c.startswith("HSC|")]; pick = np.random.RandomState(args.seed).permutation(len(cols))
    sub, rest = [cols[i] for i in pick[:args.hsc_samples]], [cols[i] for i in pick[args.hsc_samples:]]
    Y_HSC_TR, Y_HSC = CPM[sub].mean(1).values, CPM[rest].mean(1).values     # Y_HSC now = held-out samples (test target)
    print("train HSC samples:", sub, "| held-out:", rest)
    if not multi: YT = torch.tensor(Y_HSC_TR[:, None], dtype=torch.float32, device=dev)

if args.hsc_donors:
    cols = [c for c in CPM.columns if c.startswith("HSC|")]; dn = args.hsc_donors.split(",")
    sub = [c for c in cols if any(d in c for d in dn)]; rest = [c for c in cols if c not in sub]; assert sub and rest
    Y_HSC_TR, Y_HSC = CPM[sub].mean(1).values, CPM[rest].mean(1).values
    print("train HSC samples:", sub, "| held-out:", rest)
    if not multi: YT = torch.tensor(Y_HSC_TR[:, None], dtype=torch.float32, device=dev)
if args.target != "HSC":
    assert args.mode == "scratch"; Y_HSC_TR = Y[args.target].values
    YT = torch.tensor(Y_HSC_TR[:, None], dtype=torch.float32, device=dev)
par = CELL_TYPES.index(args.parent)

tr = np.where(split == "train")[0]
if args.frac < 1: tr = np.random.choice(tr, max(1, int(len(tr) * args.frac)), replace=False)
if args.max_train: tr = tr[: args.max_train]
va, te = np.where(split == "val")[0], np.where(split == "test")[0]
if args.shuffle_labels:   # own RandomState: the global RNG sequence is unchanged
    _pr = np.random.RandomState(args.seed + 999).permutation(len(tr)); YT = YT.clone(); YT[torch.as_tensor(tr, device=dev)] = YT[torch.as_tensor(tr[_pr], device=dev)]

def onehot(idx, rc=False):
    s = SEQ[idx].long()                                   # (B, L), 4 = N
    if rc and args.shift:                                 # one random shift per batch; vacated positions become N
        k = int(np.random.randint(-args.shift, args.shift + 1))
        if k > 0: s = torch.roll(s, k, 1); s[:, :k] = 4
        elif k < 0: s = torch.roll(s, k, 1); s[:, k:] = 4
    x = F.one_hot(s, 5)[..., :4].permute(0, 2, 1).float()  # (B, 4, L)
    if rc:                                                # reverse-complement half the batch (ACGT -> TGCA is a channel flip)
        m = torch.rand(len(idx), device=dev) < 0.5
        x = torch.where(m[:, None, None], x.flip(1).flip(2), x)
    return x

if args.mode in ("scratch", "multitask"): model = ARCHS[args.arch](YT.shape[1], drop=args.drop)
else:
    base = ARCHS[args.arch](len(CELL_TYPES)); base.load_state_dict(torch.load(args.pretrained, map_location="cpu"))
    if args.mode == "finetune":
        model = base; w = base.head[-1]; new = nn.Linear(w.in_features, 1)
        new.weight.data, new.bias.data = w.weight.data[par:par + 1].clone(), w.bias.data[par:par + 1].clone()  # init from MPP: pretrain never saw HSC
        base.head[-1] = new
    elif args.mode == "probe":   # linear probe: frozen trunk (eval mode), only a new last linear layer (initialised from the parent head) is trained
        w = base.head[-1]; lin = nn.Linear(w.in_features, 1)
        lin.weight.data, lin.bias.data = w.weight.data[par:par + 1].clone(), w.bias.data[par:par + 1].clone()
        base.head[-1] = nn.Identity()
        for q in base.parameters(): q.requires_grad = False
        class Probe(nn.Module):
            def __init__(s): super().__init__(); s.base, s.lin = base, lin
            def forward(s, x):
                s.base.eval()
                with torch.no_grad(): f = s.base(x)
                return s.lin(f)
        model = Probe()
    else:
        model = Residual(base, par)
        if args.freeze_bn: model.base.eval(); model.base.train = lambda m=True: model.base
model = model.to(dev)
lr = {"scratch": args.lr, "multitask": args.lr, "finetune": args.lr / 10, "residual": args.lr / 3, "probe": args.lr / 3}[args.mode]
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=args.wd)
EM = copy.deepcopy(model) if args.ema else model   # evaluated/checkpointed model (EMA of weights if --ema)
def ema_update():
    with torch.no_grad():
        for pe, p in zip(EM.parameters(), model.parameters()): pe.mul_(args.ema).add_(p.detach(), alpha=1 - args.ema)
        for be, b in zip(EM.buffers(), model.buffers()): be.copy_(b)
spe = (len(tr) + args.bs - 1) // args.bs; EV = 1
if args.min_steps: args.epochs = max(args.epochs, -(-args.min_steps // spe)); EV = max(1, round(100 / spe))
steps = args.epochs * spe
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)  # warmup + cosine decay
W = torch.ones(YT.shape[1], device=dev)
if args.drop_ct: assert multi; W[CELL_TYPES.index(args.drop_ct)] = 0
mse = lambda p, y: (((p - y) ** 2) * W).sum(1).mean() / W.sum()

# top-2k peaks by |HSC - MPP| on test chroms: where "what makes HSC distinct" lives
d_te = Y_HSC[te] - Y_MPP[te]; top = np.argsort(-np.abs(d_te))[:2000]

EB = 2048 if args.ctx <= 2000 else 256   # eval batch: smaller for 4 kb windows to fit in memory
def predict(idx):
    EM.eval(); model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(idx), EB): out.append(EM(onehot(torch.as_tensor(idx[i:i + EB], device=dev)))[:, chi if multi else 0].cpu())
    model.train(); return torch.cat(out).numpy()

def metrics(p, idx, T=None):
    t, b = (Y_HSC if T is None else T)[idx], Y_MPP[idx]; r = lambda u, v: float(np.corrcoef(u, v)[0, 1])
    m = dict(hsc_mse=float(((p - t) ** 2).mean()), hsc_pearson=r(p, t), delta_pearson=r(p - b, t - b))
    if len(idx) == len(te) and (idx == te).all():
        m.update(top2k_delta_pearson=r((p - b)[top], (t - b)[top]), top2k_mse=float(((p - t)[top] ** 2).mean()))
    return m

out = Path(args.runs_dir) / (f"{args.mode}_f{args.frac}_s{args.seed}{args.tag}"); out.mkdir(parents=True, exist_ok=True)
best, bad, log = 1e9, 0, []
for ep in range(args.epochs):
    t0 = time.time(); perm = torch.as_tensor(np.random.permutation(tr), device=dev); tot = n = 0
    for i in range(0, len(perm), args.bs):
        idx = perm[i:i + args.bs]
        loss = mse(model(onehot(idx, rc=True)), YT[idx]); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if args.ema: ema_update()
        tot += loss.item(); n += 1
    if (ep + 1) % EV and ep != args.epochs - 1: continue
    v = metrics(predict(va), va, Y_HSC_TR)
    if args.drop_ct:   # select on masked loss over the 12 heads other than drop_ct (that head is untrained)
        EM.eval()
        with torch.no_grad():
            v["sel"] = float(np.mean([mse(EM(onehot(torch.as_tensor(va[i:i + EB], device=dev))), YT[va[i:i + EB]]).item() for i in range(0, len(va), EB)]))
        model.train()
    else: v["sel"] = v["hsc_mse"]
    log.append(dict(epoch=ep, train_loss=tot / n, **{f"val_{k}": x for k, x in v.items()}, sec=round(time.time() - t0, 1))); print(log[-1], flush=True)
    if v["sel"] < best: best, bad = v["sel"], 0; torch.save(EM.state_dict(), out / "model.pt")
    else:
        bad += 1
        if bad >= args.patience: break
EM.load_state_dict(torch.load(out / "model.pt")); p = predict(te); np.save(out / "test_preds.npy", p)
res = metrics(p, te)
json.dump(dict(args=vars(args), n_train=len(tr), log=log, test=res), open(out / "metrics.json", "w"), indent=2)
if EMBARGO: print("test metrics written")
else: print("TEST", res)
