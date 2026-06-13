"""Minimal classification metrics (numpy only) — avoids the fragile sklearn
DLL chain on this Windows/numpy build."""
import numpy as np


def confusion_matrix(y_true, y_pred, n_cls):
    cm = np.zeros((n_cls, n_cls), np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def accuracy_score(y_true, y_pred):
    return float((y_true == y_pred).mean())


def f1_score(y_true, y_pred, n_cls, average="macro"):
    cm = confusion_matrix(y_true, y_pred, n_cls)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    prec = tp / np.maximum(tp + fp, 1e-12)
    rec = tp / np.maximum(tp + fn, 1e-12)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    if average == "macro":
        return float(f1.mean())
    if average == "weighted":
        support = cm.sum(1)
        return float((f1 * support).sum() / max(support.sum(), 1))
    if average is None:
        return f1
    raise ValueError(average)
