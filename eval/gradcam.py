"""Fig. 4: Grad-CAM at the stage-5 output (14x14) of the seed-42 models, on images chosen by a fixed rule:
the first two test images that all four models classify correctly and the first two that at least half get wrong.

    python -m eval.gradcam               # needs the checkpoints
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from config import DEV, FIGS, IMG, RUNS, SEEDS
from data import CLASSES, load, prep
from models import MODELS
from utils import load_model


def gradcam(m, x):
    keep = {}
    h = m.stages[-1].register_forward_hook(lambda mod, i, o: keep.update(a=o))
    m.eval()
    with torch.enable_grad():
        o = m(prep(x[None].float() / 255))
        c = o.argmax(1).item()
        g = torch.autograd.grad(o[0, c], keep['a'])[0]
    h.remove()
    cam = F.relu((g.mean((2, 3), keepdim=True) * keep['a']).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=IMG, mode='bilinear', align_corners=False)[0, 0].detach()
    return (cam / cam.max().clamp(min=1e-8)).cpu(), c


if __name__ == '__main__':
    plt.rcParams.update({'pdf.fonttype': 42})
    for ds in ('derma_c', 'organ_a'):
        s = SEEDS[0]
        X = load(ds, ['test'])['test'][0]
        P = {n: np.load(os.path.join(RUNS, f'{ds}__{n}__{s}.npz')) for n in MODELS}
        y = P[MODELS[0]]['test_y']
        right = np.stack([P[n]['test'].argmax(1) == y for n in MODELS]).sum(0)
        idx = [int(i) for i in list(np.where(right == len(MODELS))[0][:2]) + list(np.where(right <= len(MODELS) // 2)[0][:2])]
        print(ds, 'images:', idx, '(first two: all models right; last two: at least half wrong)')
        fig, ax = plt.subplots(len(idx), len(MODELS) + 1, figsize=(7.2, 1.55 * len(idx)), squeeze=False)
        for a in ax.flat:
            a.axis('off')
        for c, n in enumerate(MODELS, 1):
            m = load_model(ds, n, s)
            for r, i in enumerate(idx):
                x = X[i]
                im = x.cpu().permute(1, 2, 0).squeeze()
                cam, p = gradcam(m, x)
                ax[r, 0].imshow(im, cmap='gray'); ax[r, 0].set_title('true: ' + CLASSES[ds][y[i]], fontsize=7)
                ax[r, c].imshow(im, cmap='gray'); ax[r, c].imshow(cam, cmap='jet', alpha=0.4, vmin=0, vmax=1)
                ax[r, c].set_title(f'{n}: {CLASSES[ds][p]}', fontsize=7, color='black' if p == y[i] else 'red')
            del m
        plt.tight_layout(); fig.savefig(os.path.join(FIGS, f'gradcam_{ds}.pdf'), dpi=300); plt.close(fig)
    print('Saved gradcam_derma_c.pdf and gradcam_organ_a.pdf in figures/output')
