"""Table 5: per-model temperature scaling, and paired-bootstrap tests of ECE before and after scaling. CPU only.

One temperature per model is fitted by minimising the negative log-likelihood on its validation set.
DermaMNIST-E uses the temperature fitted on the DermaMNIST-C validation set.

    python -m eval.temperature           # reads results/logits (create them with eval.export_logits)
"""
import glob
import itertools
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

from config import LOGITS, SEEDS, TABLES
from models import MODELS

SETS = {'DC': ('derma_c', 'test'), 'DE': ('derma_c', 'external'), 'OA': ('organ_a', 'test')}
B = 2000


def ece(p, y, n=15):
    c = p.max(1); acc = (p.argmax(1) == y).astype(float)
    b = np.minimum((c * n).astype(int), n - 1); e = 0
    for i in range(n):
        m = b == i
        if m.any():
            e += m.mean() * abs(acc[m].mean() - c[m].mean())
    return e


def nll(z, y, T):
    return -log_softmax(z / T, 1)[np.arange(len(y)), y].mean()


def fit_all():
    rows = []
    for f in sorted(glob.glob(os.path.join(LOGITS, '*.npz'))):
        ds, mod, seed = os.path.basename(f)[:-4].split('__')
        d = np.load(f, allow_pickle=False)
        zv, yv = d['val'].astype(np.float64), d['val_y']
        r = minimize_scalar(lambda lt: nll(zv, yv, np.exp(lt)), bounds=(-3, 3), method='bounded')
        T = float(np.exp(r.x))
        for name, (sds, key) in SETS.items():
            if sds != ds or key not in d.files:
                continue
            z, y = d[key].astype(np.float64), d[key + '_y']
            p0, p1 = softmax(z, 1), softmax(z / T, 1)
            rows.append(dict(set=name, module=mod, seed=int(seed), T=T, ece_raw=ece(p0, y), ece_ts=ece(p1, y),
                             nll_raw=nll(z, y, 1), nll_ts=nll(z, y, T), acc=(p0.argmax(1) == y).mean(),
                             val_acc=(zv.argmax(1) == yv).mean()))
    return pd.DataFrame(rows)


def bootstrap(df, scaled):
    """Paired bootstrap over test images and matched seeds for all 6 pairs, Holm correction."""
    rng = np.random.default_rng(0)
    rows = []
    for st, (ds, key) in SETS.items():
        C, A = {}, {}
        for m in MODELS:
            for s in SEEDS:
                d = np.load(os.path.join(LOGITS, f'{ds}__{m}__{s}.npz'))
                T = df[(df.set == st) & (df.module == m) & (df.seed == s)]['T'].iloc[0] if scaled else 1.0
                p = softmax(d[key].astype(np.float64) / T, 1); y = d[key + '_y']
                C[m, s] = p.max(1); A[m, s] = (p.argmax(1) == y).astype(float)
        N = len(y)

        def e(c, a, idx):
            c = c[idx]; a = a[idx]; b = np.minimum((c * 15).astype(int), 14)
            return np.abs(np.bincount(b, a, 15) - np.bincount(b, c, 15)).sum() / len(idx)

        E = {m: np.zeros(B) for m in MODELS}
        for r in range(B):
            idx = rng.integers(0, N, N); ss = rng.choice(SEEDS, 3)
            for m in MODELS:
                E[m][r] = np.mean([e(C[m, s], A[m, s], idx) for s in ss])
        full = np.arange(N)
        pt = {m: np.mean([e(C[m, s], A[m, s], full) for s in SEEDS]) for m in MODELS}
        pr = []
        for a, b in itertools.combinations(MODELS, 2):
            dlt = E[a] - E[b]; p = min(1, 2 * min((dlt <= 0).mean(), (dlt >= 0).mean()))
            pr.append([st, a, b, pt[a] - pt[b], *np.percentile(dlt, [2.5, 97.5]), p])
        ps = np.array([x[-1] for x in pr]); o = np.argsort(ps); h = np.zeros(6); run = 0
        for i, j in enumerate(o):
            run = max(run, min(1, ps[j] * (6 - i))); h[j] = run
        for x, hh in zip(pr, h):
            rows.append(x + [hh])
    return pd.DataFrame(rows, columns=['set', 'A', 'B', 'delta', 'lo', 'hi', 'p', 'p_holm'])


if __name__ == '__main__':
    df = fit_all()
    df.to_csv(os.path.join(TABLES, 'ts_per_run.csv'), index=False)
    summary = df.groupby(['set', 'module'])[['T', 'ece_raw', 'ece_ts', 'acc', 'val_acc']].agg(['mean', 'std'])
    summary.to_csv(os.path.join(TABLES, 'ts_summary.csv'))
    print(summary.round(4).to_string(), '\n')
    for scaled, name in ((False, 'raw_bootstrap.csv'), (True, 'ts_bootstrap.csv')):
        bt = bootstrap(df, scaled)
        bt.to_csv(os.path.join(TABLES, name), index=False)
        sig = bt.groupby('set')['p_holm'].apply(lambda p: int((p < 0.05).sum())).to_dict()
        print(('scaled' if scaled else 'raw'), 'ECE: pairs significant after Holm (of 6):', sig)
