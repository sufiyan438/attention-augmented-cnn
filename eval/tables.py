"""Table 2 (main results), per-class F1 and confusion matrices, from the saved runs. CPU only.

    python -m eval.tables
"""
import itertools
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIGS, SEEDS
from data import CLASSES
from eval.metrics import confusion, per_class
from models import MODELS
from utils import export, load_runs, ms

COLS = ['Macro-F1', 'Bal. acc', 'AUC', 'Acc', 'ECE']
SETS = [('derma_c', 'test', 'DermaMNIST-C'), ('derma_c', 'external', 'DermaMNIST-E'), ('organ_a', 'test', 'OrganAMNIST')]

if __name__ == '__main__':
    R = load_runs()

    # Main results: mean ± SD over 3 seeds
    for ds, key, title in SETS:
        print(title)
        t = pd.DataFrame({n: {c: ms([R[ds, n, s][0][key][c] for s in SEEDS]) for c in COLS} for n in MODELS}).T
        t.index.name = 'Model'
        export(t, f"main_{'derma_e_external' if key == 'external' else ds}")

    # Per-class F1 (and melanoma sensitivity)
    for ds, key, title in SETS:
        k = len(CLASSES[ds])
        rep = {(n, s): per_class(confusion(R[ds, n, s][1][key + '_y'], R[ds, n, s][1][key].argmax(1), k))
               for n in MODELS for s in SEEDS}
        y = R[ds, MODELS[0], SEEDS[0]][1][key + '_y']
        t = pd.DataFrame({n: [ms([rep[n, s][0][c] for s in SEEDS], 2) for c in range(k)] for n in MODELS},
                         index=pd.Index([f'{c} (n={(y == i).sum()})' for i, c in enumerate(CLASSES[ds])], name='F1 per class'))
        if ds == 'derma_c':
            t.loc['mel sensitivity'] = [ms([rep[n, s][1][4] for s in SEEDS], 2) for n in MODELS]
        print(title)
        export(t, f"per_class_{title.lower().replace('-', '_')}")

    # Confusion matrices: summed over seeds, normalised by true class
    plt.rcParams.update({'font.size': 7, 'pdf.fonttype': 42})
    for ds, key, title in SETS:
        k = len(CLASSES[ds])
        fig, axes = plt.subplots(1, len(MODELS), figsize=(14 if k > 7 else 11, 3.6 if k > 7 else 3), constrained_layout=True)
        for a, n in zip(axes, MODELS):
            cm = sum(confusion(R[ds, n, s][1][key + '_y'], R[ds, n, s][1][key].argmax(1), k) for s in SEEDS).astype(float)
            cm /= np.maximum(cm.sum(1, keepdims=True), 1)
            a.imshow(cm, cmap='Blues', vmin=0, vmax=1)
            a.set_xticks(range(k), CLASSES[ds], rotation=60, ha='right')
            a.set_yticks(range(k), CLASSES[ds] if a is axes[0] else [])
            a.set_title(n); a.set_xlabel('Predicted')
            for i, j in itertools.product(range(k), range(k)):
                if cm[i, j] >= 0.01:
                    a.text(j, i, f'{100 * cm[i, j]:.0f}', ha='center', va='center', fontsize=5.5,
                           color='white' if cm[i, j] > 0.5 else 'black')
        axes[0].set_ylabel('True')
        fig.suptitle(f'{title}: confusion matrices (% of each true class, 3 seeds pooled)')
        fig.savefig(os.path.join(FIGS, f"confusion_{title.lower().replace('-', '_')}.pdf"))
        plt.close(fig)
    print('Saved main_*, per_class_* in results/tables and confusion_*.pdf in figures/output')
