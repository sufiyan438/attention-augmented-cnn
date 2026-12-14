"""Save validation and test logits of every trained model, for temperature scaling. Needs the checkpoints.

    python -m eval.export_logits

Writes results/logits/{dataset}__{module}__{seed}.npz with arrays val, val_y, test, test_y
(and external, external_y for DermaMNIST-C models).
"""
import os

import numpy as np

from config import LOGITS, SEEDS
from data import load_all
from models import MODELS
from utils import load_model, predict

if __name__ == '__main__':
    D = load_all()
    for ds in ('derma_c', 'organ_a'):
        sets = {'val': D[ds]['val'], 'test': D[ds]['test']}
        if ds == 'derma_c':
            sets['external'] = D['derma_e']['test']
        for n in MODELS:
            for s in SEEDS:
                m = load_model(ds, n, s)
                out = {}
                for key, (x, y) in sets.items():
                    out[key], out[key + '_y'] = predict(m, x, logits=True), y.cpu().numpy()
                np.savez_compressed(os.path.join(LOGITS, f'{ds}__{n}__{s}.npz'), **out)
                print('saved', ds, n, s)
