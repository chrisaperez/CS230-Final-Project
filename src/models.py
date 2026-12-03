"""The networks used in the report.
ConvTower: the Basset-style CNN of Settings A and B ("base" in ARCHS).
DilatedRes: the dilated residual CNN of Settings C and D ("dres").
FlatTower: ConvTower with a head that keeps position ("flat"; an explored choice in Table 3).
Residual: method (d). It adds a small CNN, whose last layer starts at zero, to the frozen parent's MPP output.
Norm picks the normalization layer: batch norm by default; layer and group norm were explored (Table 3)."""
import torch, torch.nn as nn
def Norm(kind, c):
    """'bn' (default, unchanged state-dict keys), 'gn' (GroupNorm 8 groups), 'ln' (GroupNorm 1 group = LayerNorm over C,L)."""
    return nn.BatchNorm1d(c) if kind == "bn" else nn.GroupNorm(8 if kind == "gn" else 1, c)
class ConvTower(nn.Module):
    """Small Basset-style CNN. n_out heads (1 = single cell type, 13 = multi-task)."""
    def __init__(self, n_out=1, ch=128, drop=0.2, norm="bn"):
        super().__init__()
        def blk(i, o, k, p): return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), Norm(norm, o), nn.GELU(), nn.MaxPool1d(p))
        self.body = nn.Sequential(blk(4, ch, 19, 4), blk(ch, ch, 7, 4), blk(ch, ch, 5, 4), blk(ch, ch, 3, 2))
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(drop), nn.Linear(ch, 256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, n_out))
    def forward(self, x): return self.head(self.body(x))

class Residual(nn.Module):
    """Method (d): HSC = frozen MPP prediction + small learned correction."""
    def __init__(self, base, base_idx, ch=64):
        super().__init__(); self.base, self.i = base, base_idx
        for p in self.base.parameters(): p.requires_grad = False
        self.delta = ConvTower(1, ch=ch, drop=0.3)
        nn.init.zeros_(self.delta.head[-1].weight); nn.init.zeros_(self.delta.head[-1].bias)  # starts == MPP
    def forward(self, x):
        with torch.no_grad(): b = self.base(x)[:, self.i:self.i + 1]
        return b + self.delta(x)

class FlatTower(ConvTower):
    """Same conv body, but the head keeps position (flatten 7 positions) instead of global average pooling."""
    def __init__(self, n_out=1, ch=128, drop=0.2, norm="bn"):
        super().__init__(n_out, ch, drop, norm)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(drop), nn.Linear(ch * 7, 256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, n_out))

class _Res(nn.Module):
    def __init__(self, c, dil, norm="bn"):
        super().__init__()
        self.f = nn.Sequential(Norm(norm, c), nn.GELU(), nn.Conv1d(c, c, 3, padding=dil, dilation=dil), Norm(norm, c), nn.GELU(), nn.Conv1d(c, c, 1))
    def forward(self, x): return x + self.f(x)

class DilatedRes(nn.Module):
    """Basenji/ChromBPNet-style: wide stem, stack of dilated residual blocks (receptive field covers the 1 kb window),
    position-aware pooled head (avg-pool to 10 bins, flatten)."""
    def __init__(self, n_out=1, ch=128, drop=0.2, dils=(1, 2, 4, 8, 16, 32), norm="bn"):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(4, ch, 21, padding=10), Norm(norm, ch), nn.GELU(), nn.MaxPool1d(4), *[_Res(ch, d, norm) for d in dils], Norm(norm, ch), nn.GELU())
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(10), nn.Flatten(), nn.Dropout(drop), nn.Linear(ch * 10, 256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, n_out))
    def forward(self, x): return self.head(self.body(x))

ARCHS = {"base": ConvTower, "flat": FlatTower, "dres": DilatedRes}
