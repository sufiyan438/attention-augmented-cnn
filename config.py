"""Shared settings and paths. Every script imports from here, so the protocol is defined in one place."""
import os
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, 'data')                    # downloaded datasets (.npz)
RESULTS = os.path.join(ROOT, 'results')
RUNS = os.path.join(RESULTS, 'runs')                 # one .json/.npz/.csv per trained model (+ .final.pt if trained here)
ROB = os.path.join(RESULTS, 'robustness')            # one .json per model: metrics under every corruption
LOGITS = os.path.join(RESULTS, 'logits')             # validation/test logits, used for temperature scaling
TABLES = os.path.join(RESULTS, 'tables')             # every table and statistics file behind the paper
FIGS = os.path.join(ROOT, 'figures', 'output')

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
SEEDS = [42, 43, 44]
IMG = 224
BATCH = 64
LR, WD = 3e-4, 1e-4
EPOCHS = 50                                          # fixed length, no early stopping; the final model is evaluated
DATASETS = ('derma_c', 'organ_a')                    # training sets; DermaMNIST-E ('derma_e') is test-only

for d in (DATA, RUNS, ROB, LOGITS, TABLES, FIGS):
    os.makedirs(d, exist_ok=True)


def amp():
    """bfloat16 autocast, used for training and for every evaluation."""
    return torch.autocast('cuda' if DEV == 'cuda' else 'cpu', dtype=torch.bfloat16)
