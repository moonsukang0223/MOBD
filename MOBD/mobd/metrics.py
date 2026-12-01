import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def classification(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    return dict(AUC=roc_auc_score(y, p), F1=f1_score(y, yh), ACC=accuracy_score(y, yh))


def average_precision(scores, is_true, n_true_total):
    """AP where positives absent from the candidate list count as never retrieved."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    t = np.asarray(is_true)[order]
    hits = np.cumsum(t)
    prec = hits / np.arange(1, len(t) + 1)
    return float((prec * t).sum() / max(n_true_total, 1))


def selection(selected, truth, p):
    s = set(map(int, selected))
    T = set(map(int, truth))
    tp = len(s & T)
    return dict(n_sel=len(s), TPR=tp / max(len(T), 1), precision=(tp / len(s)) if s else np.nan,
                FDP=(1 - tp / len(s)) if s else 0.0)


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(len(a | b), 1)
