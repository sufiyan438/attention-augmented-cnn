"""Table 3: paired bootstrap for all six pairs of modules, Holm correction. CPU only (a few minutes).

Every replicate resamples the test images (same images for all models) and the seeds (matched across models,
since a given seed means identical initial backbone weights and batches).

    python -m eval.bootstrap
"""
import itertools
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import SEEDS, TABLES
from data import CLASSES
from eval.metrics import per_class
from models import MODELS
from utils import load_runs

warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
B = 2000
PAIRS = list(itertools.combinations(MODELS, 2))      # 6 pairs, no module treated as the reference


def f1_bal(codes, w, k):
    cm = np.bincount(codes, weights=w, minlength=k * k).reshape(k, k)
    f1, rec = per_class(cm)
    return f1.mean(), rec.mean()


def holm(p):
    p = np.asarray(p); o = np.argsort(p); h = np.empty(len(p))
    h[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    return h


if __name__ == '__main__':
    R = load_runs()
    rng = np.random.default_rng(0)
    for ds, key, title in [('derma_c', 'test', 'DermaMNIST-C test'), ('organ_a', 'test', 'OrganAMNIST test'),
                           ('derma_c', 'external', 'DermaMNIST-E external test')]:
        t0 = time.time()
        k = len(CLASSES[ds])
        y = R[ds, 'CBAM', SEEDS[0]][1][key + '_y']; n = len(y)
        probs = {m: [R[ds, m, s][1][key] for s in SEEDS] for m in MODELS}
        codes = {m: [y * k + p.argmax(1) for p in probs[m]] for m in MODELS}
        do_auc = key == 'external'                   # AUC only where it is not saturated
        names = ['Macro-F1', 'Bal. acc'] + (['AUC'] if do_auc else [])
        boot = {m: {q: np.empty(B) for q in names} for m in MODELS}
        for b in range(B):
            w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
            sd = rng.integers(0, len(SEEDS), len(SEEDS))
            for m in MODELS:
                vals = [f1_bal(codes[m][j], w, k) for j in sd]
                boot[m]['Macro-F1'][b] = np.mean([v[0] for v in vals])
                boot[m]['Bal. acc'][b] = np.mean([v[1] for v in vals])
                if do_auc:
                    boot[m]['AUC'][b] = np.mean([roc_auc_score(y, probs[m][j] / probs[m][j].sum(1, keepdims=True),
                                                               multi_class='ovr', average='macro', sample_weight=w) for j in sd])
        rows = []
        for q in names:
            obs = {m: np.mean([R[ds, m, s][0][key][q] for s in SEEDS]) for m in MODELS}
            ps, part = [], []
            for a, c in PAIRS:
                d = boot[a][q] - boot[c][q]
                d = d[np.isfinite(d)]
                lo, hi = np.percentile(d, [2.5, 97.5])
                ps.append(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / B))
                part.append([q, f'{a} − {c}', obs[a] - obs[c], lo, hi])
            for r, p, h in zip(part, ps, holm(ps)):
                rows.append(r + [p, h])
        t = pd.DataFrame(rows, columns=['Metric', 'Comparison', 'Δ', 'CI low', 'CI high', 'p', 'p (Holm)'])
        out = pd.DataFrame({'Δ': t['Δ'].map('{:+.3f}'.format).values,
                            '95% CI': [f'[{a:+.3f}, {b:+.3f}]' for a, b in zip(t['CI low'], t['CI high'])],
                            'p (Holm)': t['p (Holm)'].map('{:.3f}'.format).values,
                            'Significant': np.where(t['p (Holm)'] < 0.05, 'yes', '')},
                           index=pd.MultiIndex.from_frame(t[['Metric', 'Comparison']]))
        out.to_csv(os.path.join(TABLES, f"stats_{title.split()[0].lower().replace('-', '_')}.csv"))
        print(f'\n{title}  ({B} replicates, {time.time() - t0:.0f} s)\n{out.to_string()}')
