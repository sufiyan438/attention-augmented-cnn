"""MedNet backbone (as in the original repository) with an exchangeable attention module."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import ATT

MODELS = list(ATT)                                    # ['CBAM', 'CoordAtt', 'SimAM', 'FcaNet']
EXPECTED_PARAMS = {'CBAM': 3269581, 'CoordAtt': 3230202, 'SimAM': 3092386, 'FcaNet': 3266978}


class DSConv(nn.Module):
    """Depthwise separable convolution: 3x3 depthwise, 1x1 pointwise, batch norm, ReLU."""
    def __init__(self, i, o, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(i, i, 3, stride, 1, groups=i, bias=False)
        self.pw = nn.Conv2d(i, o, 1, bias=False)
        self.bn = nn.BatchNorm2d(o)

    def forward(self, x):
        return F.relu(self.bn(self.pw(self.dw(x))))


class Block(nn.Module):
    """Two DS convolutions, then attention, plus a 1x1 convolutional shortcut."""
    def __init__(self, i, o, stride):
        super().__init__()
        self.conv = nn.Sequential(DSConv(i, o, stride), DSConv(o, o))
        self.att = nn.Identity()                              # replaced by the attention module
        self.short = nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        return self.att(self.conv(x)) + self.short(x)


class MedNet(nn.Module):
    WIDTHS = [64, 128, 256, 512, 1024]

    def __init__(self, n_classes, att):
        super().__init__()
        self.stages = nn.Sequential(*[Block(i, o, 1 if i == 3 else 2)
                                      for i, o in zip([3] + self.WIDTHS, self.WIDTHS)])
        self.drop = nn.Dropout(0.4)
        self.fc1, self.fc2 = nn.Linear(1024, 256), nn.Linear(256, n_classes)
        # Attention is created last, so for a given seed every model starts from the same backbone weights
        for block, c in zip(self.stages, self.WIDTHS):
            block.att = att(c)

    def forward(self, x):
        x = self.stages(x).mean((2, 3))
        return self.fc2(self.drop(self.fc1(x)))


def build(name, n_classes, seed=0):
    torch.manual_seed(seed)
    return MedNet(n_classes, ATT[name])
