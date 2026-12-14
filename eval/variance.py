"""Table 4: variance decomposition (two-way ANOVA, module x seed) and ranking stability (Kendall's W). CPU only.

    python -m eval.variance
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from config import RUNS, SEEDS, TABLES
from models import MODELS

SETS = [('derma_c', 'test', 'DermaMNIST-C'), ('derma_c', 'external', 'DermaMNIST-E'), ('organ_a', 'test', 'OrganAMNIST')]

if __name__ == '__main__':
    J = {(ds, m, s): json.load(open(os.path.join(RUNS, f'{ds}__{m}__{s}.json')))
         for ds in ('derma_c', 'organ_a') for m in MODELS for s in SEEDS}

    # 1. Share of variance from module, seed and interaction (seed as blocking factor)
    rows = []
    for ds, key, title in SETS:
        for q in ['Macro-F1', 'Bal. acc', 'AUC', 'ECE']:
            X = np.array([[J[ds, m, s][key][q] for s in SEEDS] for m in MODELS])
            g, a, b = X.mean(), len(MODELS), len(SEEDS)
            ss_m = b * ((X.mean(1) - g) ** 2).sum(); ss_s = a * ((X.mean(0) - g) ** 2).sum()
            ss_r = ((X - g) ** 2).sum() - ss_m - ss_s; tot = ss_m + ss_s + ss_r
            F = (ss_m / (a - 1)) / (ss_r / ((a - 1) * (b - 1)))
            rows.append({'Test set': title, 'Metric': q, 'Module %': 100 * ss_m / tot, 'Seed %': 100 * ss_s / tot,
                         'Interaction %': 100 * ss_r / tot, 'p (module)': stats.f.sf(F, a - 1, (a - 1) * (b - 1)),
                         'Range of module means': X.mean(1).max() - X.mean(1).min(), 'Mean seed SD': X.std(1, ddof=1).mean()})
    VAR = pd.DataFrame(rows); VAR.to_csv(os.path.join(TABLES, 'variance_decomposition.csv'), index=False)
    print(VAR.round(3).to_string(), '\n')

    # 2. Ranking stability: Kendall's W across seeds and first places (rank 1 = best; lowest is best for ECE)
    rows = []
    for q in ('Macro-F1', 'AUC', 'ECE'):
        sign = 1 if q == 'ECE' else -1
        for ds, key, title in SETS:
            Rk = np.array([stats.rankdata(sign * np.array([J[ds, m, s][key][q] for m in MODELS])) for s in SEEDS])
            k, n = Rk.shape
            W = 12 * ((Rk.sum(0) - Rk.sum(0).mean()) ** 2).sum() / (k ** 2 * (n ** 3 - n))
            rows.append({'Metric': q, 'Test set': title, "Kendall's W": W,
                         **{f'{m} mean rank': Rk[:, i].mean() for i, m in enumerate(MODELS)},
                         **{f'{m} 1st places': int((Rk[:, i] == 1).sum()) for i, m in enumerate(MODELS)}})
    RANK = pd.DataFrame(rows); RANK.to_csv(os.path.join(TABLES, 'ranking_stability.csv'), index=False)
    print(RANK.round(2).to_string(), '\n')

    # 3. Agreement between in-distribution and external rankings
    for q in ('Macro-F1', 'AUC'):
        mean_c = [np.mean([J['derma_c', m, s]['test'][q] for s in SEEDS]) for m in MODELS]
        mean_e = [np.mean([J['derma_c', m, s]['external'][q] for s in SEEDS]) for m in MODELS]
        print(f'{q}: Kendall tau between DermaMNIST-C and DermaMNIST-E rankings = {stats.kendalltau(mean_c, mean_e)[0]:+.2f}')
