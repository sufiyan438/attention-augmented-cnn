"""Prediction, checkpoint loading and table export shared by the evaluation scripts."""
import json
import os

import numpy as np
import pandas as pd
import torch

from config import DEV, RUNS, SEEDS, TABLES, amp
from data import CLASSES, prep
from models import MODELS, build


@torch.no_grad()
def predict(m, x, f=None, bs=256, logits=False):
    """Class probabilities (or logits) without augmentation. f: optional corruption applied to each batch."""
    m.eval()
    out = []
    for i in range(0, len(x), bs):
        b = x[i:i + bs].float() / 255
        if f is not None:
            b = f(b, i)
        with amp():
            o = m(prep(b))
        out.append(o.float() if logits else o.float().softmax(1))
    return torch.cat(out).cpu().numpy()


def load_model(ds, name, seed):
    m = build(name, len(CLASSES[ds]), seed).to(DEV)
    m.load_state_dict(torch.load(os.path.join(RUNS, f'{ds}__{name}__{seed}.final.pt'), map_location=DEV))
    return m.eval()


def load_runs():
    """{(ds, model, seed): (summary json, saved test probabilities)} for all 24 runs."""
    R = {}
    for ds in ('derma_c', 'organ_a'):
        for name in MODELS:
            for seed in SEEDS:
                p = os.path.join(RUNS, f'{ds}__{name}__{seed}')
                R[ds, name, seed] = (json.load(open(p + '.json')), dict(np.load(p + '.npz')))
    return R


def ms(v, d=3):
    return f'{np.mean(v):.{d}f} ± {np.std(v, ddof=1):.{d}f}'


def export(t, name):
    """Save a table as .csv and as a LaTeX tabular."""
    t.to_csv(os.path.join(TABLES, f'{name}.csv'))
    esc = lambda s: str(s).replace('±', r'$\pm$').replace('%', r'\%').replace('_', r'\_').replace('−', '-')
    head = ' & '.join([esc(t.index.name or '')] + [esc(c) for c in t.columns]) + r' \\ \hline'
    rows = [' & '.join([esc(i)] + [esc(x) for x in r]) + r' \\' for i, r in zip(t.index, t.values)]
    with open(os.path.join(TABLES, f'{name}.tex'), 'w') as f:
        f.write('\\begin{tabular}{l' + 'c' * t.shape[1] + '}\n\\hline\n' + head + '\n' + '\n'.join(rows)
                + '\n\\hline\n\\end{tabular}\n')
    print(t.to_string(), '\n')
