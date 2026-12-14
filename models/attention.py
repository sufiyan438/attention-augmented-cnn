"""The four attention modules. Each takes (N, C, H, W) and returns the same shape."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CBAM(nn.Module):
    """Channel then spatial attention, as in the MedNet repository."""
    def __init__(self, c, r=16):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(c, c // r), nn.ReLU(), nn.Linear(c // r, c))
        self.conv = nn.Conv2d(2, 1, 7, padding=3)

    def forward(self, x):
        x = x * torch.sigmoid(self.mlp(x.mean((2, 3))) + self.mlp(x.amax((2, 3))))[..., None, None]
        return x * torch.sigmoid(self.conv(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)))


class CoordAtt(nn.Module):
    """Coordinate Attention: pools along height and width separately, so position is kept."""
    def __init__(self, c, r=32):
        super().__init__()
        m = max(8, c // r)
        self.reduce = nn.Sequential(nn.Conv2d(c, m, 1), nn.BatchNorm2d(m), nn.Hardswish())
        self.h, self.w = nn.Conv2d(m, c, 1), nn.Conv2d(m, c, 1)

    def forward(self, x):
        H, W = x.shape[2:]
        y = torch.cat([x.mean(3, keepdim=True), x.mean(2, keepdim=True).transpose(2, 3)], 2)
        h, w = self.reduce(y).split([H, W], 2)
        return x * self.h(h).sigmoid() * self.w(w.transpose(2, 3)).sigmoid()


class SimAM(nn.Module):
    """Parameter-free: weights each activation by how much it stands out in its channel."""
    def __init__(self, c, lam=1e-4):
        super().__init__()
        self.lam = lam

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):    # full precision for the sums
            z = x.float()
            d = (z - z.mean((2, 3), keepdim=True)).pow(2)
            var = d.sum((2, 3), keepdim=True) / (z.shape[2] * z.shape[3] - 1)
            a = torch.sigmoid(d / (4 * (var + self.lam)) + 0.5)
        return x * a.to(x.dtype)


class FcaNet(nn.Module):
    """Channel attention using 16 DCT frequencies instead of average pooling (FcaNet-TS selection)."""
    U = [0, 0, 6, 0, 0, 1, 1, 4, 5, 1, 3, 0, 0, 0, 3, 2]
    V = [0, 1, 0, 5, 2, 0, 2, 0, 0, 6, 0, 4, 6, 3, 5, 2]
    SIZE = {64: 56, 128: 28, 256: 14, 512: 7, 1024: 7}         # DCT grid per stage width

    def __init__(self, c, r=16):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(c, c // r, bias=False), nn.ReLU(),
                                nn.Linear(c // r, c, bias=False), nn.Sigmoid())
        k = self.k = self.SIZE[c]
        t = (torch.arange(k) + 0.5) / k
        basis = lambda f: torch.cos(math.pi * f * t) / math.sqrt(k) * (math.sqrt(2) if f else 1)
        w, m = torch.zeros(c, k, k), c // 16
        for i, (u, v) in enumerate(zip(self.U, self.V)):
            w[i * m:(i + 1) * m] = basis(u * (k // 7))[:, None] * basis(v * (k // 7))[None]
        self.register_buffer('dct', w)                        # fixed, not trained

    def forward(self, x):
        y = x if x.shape[-2:] == (self.k, self.k) else F.adaptive_avg_pool2d(x, self.k)
        return x * self.fc((y * self.dct).sum((2, 3)))[..., None, None]


ATT = {'CBAM': CBAM, 'CoordAtt': CoordAtt, 'SimAM': SimAM, 'FcaNet': FcaNet}
