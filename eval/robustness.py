"""Robustness: every trained model on five corruptions at three strengths, then Table 6 robustness columns.

    python -m eval.robustness            # needs the checkpoints (GPU recommended); skips models already done
    python -m eval.robustness --tables   # tables only, from results/robustness (CPU)
"""
import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from config import DEV, IMG, ROB, RUNS, SEEDS
from eval.metrics import metrics
from models import MODELS
from utils import export, load_model, ms, predict


# ---------- Five corruptions at three strengths, applied identically to every model ----------
def noise(s):        return lambda b, i: (b + s * torch.randn(b.shape, device=b.device,
                                          generator=torch.Generator(b.device).manual_seed(1000 + i))).clamp(0, 1)
def blur(s):         return lambda b, i: TF.gaussian_blur(b, 2 * math.ceil(3 * s) + 1, s)
def low_contrast(s): return lambda b, i: ((b - b.mean((1, 2, 3), keepdim=True)) * s + b.mean((1, 2, 3), keepdim=True)).clamp(0, 1)
def darken(s):       return lambda b, i: (b - s).clamp(0, 1)
def pixelate(s):     return lambda b, i: F.interpolate(F.interpolate(b, size=IMG // s, mode='area'), size=IMG, mode='nearest')


CORR = {'noise': (noise, [0.04, 0.08, 0.16]), 'blur': (blur, [1, 2, 4]), 'low contrast': (low_contrast, [0.7, 0.5, 0.3]),
        'darken': (darken, [0.1, 0.2, 0.3]), 'pixelate': (pixelate, [2, 4, 8])}


def evaluate_all():
    from data import load
    ALL = [(ds, n, s) for ds in ('derma_c', 'organ_a') for s in SEEDS for n in MODELS]
    data = {}
    for k, (ds, name, seed) in enumerate(ALL, 1):
        out = os.path.join(ROB, f'{ds}__{name}__{seed}.json')
        if os.path.exists(out):
            continue
        if ds not in data:
            data[ds] = load(ds, ['test'])['test']
        t0 = time.time()
        m = load_model(ds, name, seed)
        x, y = data[ds][0], data[ds][1].cpu().numpy()
        res = {'clean': metrics(y, predict(m, x))}
        saved = json.load(open(os.path.join(RUNS, f'{ds}__{name}__{seed}.json')))['test']['Macro-F1']
        res['clean_matches_saved'] = abs(res['clean']['Macro-F1'] - saved) < 0.005
        for c, (f, strengths) in CORR.items():
            res[c] = [metrics(y, predict(m, x, f(s))) for s in strengths]
        with open(out + '.tmp', 'w') as fh:
            json.dump(res, fh)
        os.replace(out + '.tmp', out)
        avg = np.mean([r['Macro-F1'] for c in CORR for r in res[c]])
        print(f"[{k}/{len(ALL)}] {ds} {name:9s} seed {seed}: clean F1 {res['clean']['Macro-F1']:.3f} "
              f"(matches saved: {res['clean_matches_saved']}) | corrupted F1 {avg:.3f} | {time.time() - t0:.0f} s", flush=True)
        del m
        if DEV == 'cuda':
            torch.cuda.empty_cache()


def tables():
    """Macro-F1 under each corruption (mean over 3 strengths), mean ± SD over seeds."""
    R = {(ds, n, s): json.load(open(os.path.join(ROB, f'{ds}__{n}__{s}.json')))
         for ds in ('derma_c', 'organ_a') for n in MODELS for s in SEEDS}
    for ds, title in (('derma_c', 'DermaMNIST-C'), ('organ_a', 'OrganAMNIST')):
        rows = {}
        for n in MODELS:
            clean = [R[ds, n, s]['clean']['Macro-F1'] for s in SEEDS]
            per_c = {c: [np.mean([r['Macro-F1'] for r in R[ds, n, s][c]]) for s in SEEDS] for c in CORR}
            mean_c = np.mean([per_c[c] for c in CORR], 0)
            ece_c = [np.mean([r['ECE'] for c in CORR for r in R[ds, n, s][c]]) for s in SEEDS]
            rows[n] = {'Clean': ms(clean), **{c: ms(per_c[c]) for c in CORR}, 'Mean corrupted': ms(mean_c),
                       'Retained (%)': ms(100 * mean_c / np.array(clean), 1), 'ECE corrupted': ms(ece_c)}
        t = pd.DataFrame(rows).T; t.index.name = 'Macro-F1'
        print(title)
        export(t, f"robustness_{title.lower().replace('-', '_')}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tables', action='store_true', help='only rebuild the tables from saved results')
    if not ap.parse_args().tables:
        evaluate_all()
    tables()
