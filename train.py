"""Train one or more models for exactly 50 epochs and evaluate the final model.

    python train.py                                   # all 24 runs (2 datasets x 4 modules x 3 seeds)
    python train.py --dataset derma_c --attention SimAM --seed 42

Writes results/runs/{dataset}__{module}__{seed}.json / .npz / .csv / .final.pt.
Runs that already have a .json are skipped; an interrupted run resumes from its .resume.pt.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from config import BATCH, DEV, EPOCHS, LR, RUNS, SEEDS, WD, amp
from data import CLASSES, FLIPS, augment, load_all, prep
from eval.metrics import metrics
from models import MODELS, build
from utils import predict

SAVE_MINUTES = 2                                      # save progress about every 2 minutes


def class_weights(y, k):
    """Rare classes count more: inverse square root of the training count, normalised to mean 1."""
    w = torch.bincount(y, minlength=k).float().pow(-0.5)
    return w / w.mean()


def focal_loss(logits, y, w, gamma=2):
    ce = F.cross_entropy(logits.float(), y, reduction='none')
    return (w[y] * (1 - torch.exp(-ce)) ** gamma * ce).mean()


def train_epoch(m, opt, D, ds, w, seed, ep):
    """Batches and augmentations depend only on seed and epoch, so all four models see the same ones."""
    x, y = D[ds]['train']
    g = torch.Generator(DEV).manual_seed(seed * 1000 + ep)
    torch.manual_seed(seed * 1000 + ep)                                  # dropout
    perm = torch.randperm(len(x), device=DEV, generator=g)
    m.train()
    total, steps = 0.0, len(x) // BATCH
    for s in range(steps):
        j = perm[s * BATCH:(s + 1) * BATCH]
        xb = prep(augment(x[j].float() / 255, FLIPS[ds], g))
        with amp():
            logits = m(xb)
        loss = focal_loss(logits, y[j], w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        total += loss.detach()
    return float(total) / steps


def save(obj, path):                                  # write, then rename: never leaves a half-written file
    torch.save(obj, path + '.tmp')
    os.replace(path + '.tmp', path)


def run(D, ds, name, seed):
    out = os.path.join(RUNS, f'{ds}__{name}__{seed}')
    if os.path.exists(out + '.json'):
        print('  already finished, skipping')
        return json.load(open(out + '.json'))

    k = len(CLASSES[ds])
    m = build(name, k, seed).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-6)
    w = class_weights(D[ds]['train'][1], k)
    xv, yv = D[ds]['val'][0], D[ds]['val'][1].cpu().numpy()
    st = {'epoch': 0, 'log': [], 'seconds': 0.0}

    if os.path.exists(out + '.resume.pt'):
        c = torch.load(out + '.resume.pt', map_location=DEV, weights_only=False)
        m.load_state_dict(c['model']); opt.load_state_dict(c['opt']); sch.load_state_dict(c['sch'])
        st = c['st']
        print(f"  resuming after epoch {st['epoch']}")

    last_save = time.time()
    while st['epoch'] < EPOCHS:
        t0 = time.time()
        loss = train_epoch(m, opt, D, ds, w, seed, st['epoch'])
        sch.step()
        assert np.isfinite(loss), 'training diverged'
        st['epoch'] += 1
        row = {'epoch': st['epoch'], 'train_loss': loss}
        if st['epoch'] % 5 == 0:                      # validation is only for monitoring, it selects nothing
            v = metrics(yv, predict(m, xv))
            row.update({f'val {a}': b for a, b in v.items()})
            print(f"  epoch {st['epoch']:2d} | loss {loss:.4f} | val AUC {v['AUC']:.4f} | val F1 {v['Macro-F1']:.4f}", flush=True)
        st['log'].append(row)
        st['seconds'] += time.time() - t0
        if time.time() - last_save > SAVE_MINUTES * 60:
            save({'model': m.state_dict(), 'opt': opt.state_dict(), 'sch': sch.state_dict(), 'st': st}, out + '.resume.pt')
            last_save = time.time()

    # Test the final model
    probs, res = {}, {'ds': ds, 'model': name, 'seed': seed, 'epochs_run': EPOCHS, 'minutes': st['seconds'] / 60,
                      'gpu': torch.cuda.get_device_name() if DEV == 'cuda' else 'cpu'}
    tests = {'test': ds, **({'external': 'derma_e'} if ds == 'derma_c' and 'derma_e' in D else {})}
    for key, src in tests.items():
        x, y = D[src]['test']
        probs[key], probs[key + '_y'] = predict(m, x), y.cpu().numpy()
        res[key] = metrics(probs[key + '_y'], probs[key])

    save(m.state_dict(), out + '.final.pt')
    np.savez_compressed(out + '.npz', **probs)
    pd.DataFrame(st['log']).to_csv(out + '.csv', index=False)
    with open(out + '.json.tmp', 'w') as f:
        json.dump(res, f)
    os.replace(out + '.json.tmp', out + '.json')     # written last: marks the run as finished
    if os.path.exists(out + '.resume.pt'):
        os.remove(out + '.resume.pt')
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['derma_c', 'organ_a', 'all'], default='all')
    ap.add_argument('--attention', choices=MODELS + ['all'], default='all')
    ap.add_argument('--seed', type=int, choices=SEEDS + [0], default=0, help='0 = all three seeds')
    a = ap.parse_args()
    if DEV == 'cuda':
        torch.backends.cudnn.benchmark = True
    datasets = ['derma_c', 'organ_a'] if a.dataset == 'all' else [a.dataset]
    D = load_all(datasets)
    grid = [(s, ds, n) for s in (SEEDS if a.seed == 0 else [a.seed]) for ds in datasets
            for n in (MODELS if a.attention == 'all' else [a.attention])]
    for i, (seed, ds, name) in enumerate(grid, 1):
        print(f'\n[{i}/{len(grid)}] {ds} | {name} | seed {seed}', flush=True)
        r = run(D, ds, name, seed)
        print('  test:', {q: round(v, 4) for q, v in r['test'].items()}, flush=True)
        if DEV == 'cuda':
            torch.cuda.empty_cache()
