"""Metrics used throughout: macro-F1, balanced accuracy, macro one-vs-rest AUC, accuracy, ECE (15 bins)."""
import numpy as np
from sklearn.metrics import roc_auc_score


def confusion(y, pred, k):
    return np.bincount(y * k + pred, minlength=k * k).reshape(k, k)      # rows = true, columns = predicted


def per_class(cm):
    tp = np.diag(cm)
    recall = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1)
    return f1, recall


def ece(y, p, bins=15):
    """Expected calibration error: average gap between confidence and accuracy."""
    conf, correct = p.max(1), p.argmax(1) == y
    b = np.minimum((conf * bins).astype(int), bins - 1)
    return sum(abs(correct[b == j].mean() - conf[b == j].mean()) * (b == j).mean()
               for j in range(bins) if (b == j).any())


def metrics(y, p):
    cm = confusion(y, p.argmax(1), p.shape[1])
    f1, recall = per_class(cm)
    q = p.astype(np.float64)
    q /= q.sum(1, keepdims=True)
    return {'Macro-F1': float(f1.mean()), 'Bal. acc': float(recall.mean()),
            'AUC': float(roc_auc_score(y, q, multi_class='ovr', average='macro')),
            'Acc': float(np.trace(cm) / cm.sum()), 'ECE': float(ece(y, p))}
