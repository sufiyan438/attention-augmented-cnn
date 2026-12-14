"""Dataset download (with checksum), loading and augmentation."""
import hashlib
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from config import DATA, DEV, IMG

Z = 'https://zenodo.org/records/'
FILES = {   # name: (file name, url, official md5)
    'derma_c': ('dermamnist_corrected_224.npz', Z + '12739457/files/dermamnist_corrected_224.npz?download=1', '84920fb70c83b234c295b6f0d4ae2bc0'),
    'derma_e': ('dermamnist_extended_224.npz',  Z + '12739457/files/dermamnist_extended_224.npz?download=1',  'b59d6a78a036a0bb48a1eff13d94333c'),
    'organ_a': ('organamnist_224.npz',          Z + '10519652/files/organamnist_224.npz?download=1',          '50747347e05c87dd3aaf92c49f9f3170'),
}
CLASSES = {
    'derma_c': ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'],
    'organ_a': ['bladder', 'femur-L', 'femur-R', 'heart', 'kidney-L', 'kidney-R',
                'liver', 'lung-L', 'lung-R', 'pancreas', 'spleen'],
}
CLASSES['derma_e'] = CLASSES['derma_c']
FLIPS = {'derma_c': True, 'organ_a': False}          # a flip turns a left organ into a right one
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def fetch(name):
    fname, url, want = FILES[name]
    path = os.path.join(DATA, fname)
    if not (os.path.exists(path) and md5(path) == want):
        print(f'{name}: downloading')
        torch.hub.download_url_to_file(url, path)
        assert md5(path) == want, f'{name}: download is corrupted, run again'
    return path


def load(name, splits):
    """uint8 images (N, C, H, W) and int64 labels, kept on the device."""
    out = {}
    with np.load(fetch(name)) as z:
        for s in splits:
            x = torch.from_numpy(z[f'{s}_images'])
            y = torch.from_numpy(z[f'{s}_labels'].reshape(-1).astype(np.int64))
            x = x[:, None] if x.ndim == 3 else x.permute(0, 3, 1, 2).contiguous()
            assert x.dtype == torch.uint8 and x.shape[-2:] == (IMG, IMG) and len(x) == len(y)
            out[s] = (x.to(DEV), y.to(DEV))
    return out


def load_all(datasets=('derma_c', 'organ_a'), external=True):
    D = {ds: load(ds, ['train', 'val', 'test']) for ds in datasets}
    if external and 'derma_c' in datasets:
        D['derma_e'] = load('derma_e', ['test'])
    return D


def prep(x):
    """Float images in [0, 1] -> 3 channels, ImageNet normalisation. Used for train, val and test."""
    if x.shape[1] == 1:
        x = x.expand(-1, 3, -1, -1)
    return (x - MEAN) / STD


def augment(x, flips, g):
    """Training only. x: float (N, C, H, W) in [0, 1]; g: random generator on the device."""
    n = len(x)
    rand = lambda: torch.rand(n, device=x.device, generator=g)
    uni = lambda a: (rand() * 2 - 1) * a                      # uniform in [-a, a]

    # Shift 10%, scale 10%, rotate 20 degrees, applied to half of the images
    on = (rand() < 0.5).float()
    angle = uni(math.radians(20)) * on
    scale = 1 + uni(0.1) * on
    tx, ty = uni(0.2) * on, uni(0.2) * on                      # grid spans [-1, 1], so 0.2 = 10%

    # Horizontal and vertical flips, each with probability 0.5 (skin images only)
    fh = 1 - 2 * (rand() < 0.5).float()
    fv = 1 - 2 * (rand() < 0.5).float()
    if not flips:
        fh, fv = torch.ones_like(fh), torch.ones_like(fv)

    c, s = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.stack([torch.stack([c * fh, -s * fv, tx], 1),
                         torch.stack([s * fh, c * fv, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode='reflection', align_corners=False)

    # Brightness and contrast +/-20%, applied to 20% of the images
    on = (rand() < 0.2).float()
    contrast = (1 + uni(0.2) * on).view(-1, 1, 1, 1)
    brightness = (uni(0.2) * on).view(-1, 1, 1, 1)
    return (x * contrast + brightness).clamp(0, 1)
