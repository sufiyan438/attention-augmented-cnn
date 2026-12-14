"""Table 6 efficiency columns: parameters, GMac, latency (batch 1) and throughput (batch 64). Needs a CUDA GPU.

    python -m eval.speed
"""
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from config import DEV, IMG, RUNS, SEEDS, TABLES, amp
from models import MODELS, build


def macs(m):
    """Multiply-accumulate operations of all conv and linear layers for one 224x224 image."""
    total = [0]
    def count(layer, inp, out):
        per_output = layer.weight[0].numel() if isinstance(layer, nn.Conv2d) else layer.in_features
        total[0] += out.numel() * per_output
    hooks = [l.register_forward_hook(count) for l in m.modules() if isinstance(l, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        m(torch.randn(1, 3, IMG, IMG, device=DEV))
    for h in hooks:
        h.remove()
    return total[0]


def speed(name, reps=200, warmup=30):
    m = build(name, 7).to(DEV).eval()
    r = {'Model': name, 'Params (M)': sum(p.numel() for p in m.parameters()) / 1e6,
         'Attention params (K)': sum(p.numel() for b in m.stages for p in b.att.parameters()) / 1e3,
         'GMac': macs(m) / 1e9}
    for bs, key in ((1, 'Latency, 1 image (ms)'), (64, 'Throughput, batch 64 (img/s)')):
        x = torch.randn(bs, 3, IMG, IMG, device=DEV)
        t = []
        with torch.no_grad(), amp():
            for i in range(warmup + reps):
                torch.cuda.synchronize(); t0 = time.perf_counter()
                m(x)
                torch.cuda.synchronize()
                if i >= warmup:
                    t.append(time.perf_counter() - t0)
        r[key] = 1000 * np.median(t) if bs == 1 else bs / np.median(t)
    # training time per epoch, from runs trained on this same GPU type
    for ds in ('derma_c', 'organ_a'):
        js = [json.load(open(os.path.join(RUNS, f'{ds}__{name}__{s}.json'))) for s in SEEDS]
        js = [j for j in js if j.get('gpu') == torch.cuda.get_device_name()]
        r[f'Train s/epoch ({ds})'] = np.mean([j['minutes'] * 60 / j['epochs_run'] for j in js]) if js else np.nan
    return r


if __name__ == '__main__':
    assert DEV == 'cuda', 'speed is measured on a CUDA GPU'
    SPEED = pd.DataFrame([speed(n) for n in MODELS]).set_index('Model')
    SPEED.to_csv(os.path.join(TABLES, 'speed.csv'))
    print('GPU:', torch.cuda.get_device_name(), '| inference in bf16, as in evaluation')
    print(SPEED.round(3).to_string())
