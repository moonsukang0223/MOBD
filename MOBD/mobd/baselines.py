"""Comparator methods (all fitted on training data only)."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler

from . import autograd as ag
from .chaos_en import cv_select, fit_weighted_en, _sigmoid


def _scale(Xtr, Xte):
    s = StandardScaler().fit(Xtr)
    return s.transform(Xtr), s.transform(Xte)


def lasso_lr(Xtr, ytr, Xte, seed=0):
    Xtr, Xte = _scale(Xtr, Xte)
    m = LogisticRegressionCV(Cs=15, cv=5, l1_ratios=(1.0,), solver="saga", scoring="neg_log_loss", max_iter=5000,
                             random_state=seed).fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1], np.abs(m.coef_.ravel())


def elasticnet_lr(Xtr, ytr, Xte, seed=0):
    Xtr, Xte = _scale(Xtr, Xte)
    a, lam, _ = cv_select(Xtr, ytr, seed=seed)
    beta, b = fit_weighted_en(Xtr, ytr, lam, a)
    return _sigmoid(Xte @ beta + b), np.abs(beta)


def random_forest(Xtr, ytr, Xte, seed=0):
    m = RandomForestClassifier(500, random_state=seed, n_jobs=1).fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1], m.feature_importances_


def svm_rbf(Xtr, ytr, Xte, seed=0):
    Xtr, Xte = _scale(Xtr, Xte)
    g = GridSearchCV(SVC(kernel="rbf", probability=True, random_state=seed),
                     {"C": [0.1, 1, 10], "gamma": ["scale", 1e-3]}, cv=5, scoring="roc_auc").fit(Xtr, ytr)
    return g.predict_proba(Xte)[:, 1], None


def mlp(Xtr, ytr, Xte, seed=0):
    Xtr, Xte = _scale(Xtr, Xte)
    m = MLPClassifier((128, 32), alpha=1e-2, early_stopping=True, max_iter=500, random_state=seed).fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1], None


# ------------------------------------------------------------------ MOGONET
def _patient_graph(X, train_idx, avg_edges=2):
    """Cosine-similarity patient graph with threshold giving `avg_edges` edges/node
    (MOGONET adjacency construction)."""
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    S = Xn @ Xn.T
    Str = S[np.ix_(train_idx, train_idx)]
    vals = np.sort(Str.ravel())[::-1]
    thr = vals[min(len(vals) - 1, avg_edges * len(train_idx))]
    A = np.where(S >= thr, S, 0.0)
    A = np.maximum(A, A.T)
    np.fill_diagonal(A, 1.0)
    d = A.sum(1)
    return A / d[:, None]


def mogonet(blocks_tr, ytr, blocks_te, seed=0, hidden=(200, 200, 100), epochs_pre=300, epochs=1000, lr=1e-3):
    """NumPy re-implementation of MOGONET (Wang et al., Nat Commun 2021):
    omics-specific 3-layer GCNs on patient similarity graphs (transductive, as in
    the original) + View Correlation Discovery Network (VCDN) for fusion."""
    rng = np.random.default_rng(seed)
    ntr = blocks_tr[0].shape[0]
    Xs, As = [], []
    for btr, bte in zip(blocks_tr, blocks_te):
        btr, bte = _scale(btr, bte)
        X = np.vstack([btr, bte]).astype(np.float32)
        Xs.append(X)
        As.append(ag.Tensor(_patient_graph(X, np.arange(ntr)).astype(np.float32)))
    P = lambda *s: ag.param((rng.normal(0, 1, s) * np.sqrt(2.0 / s[0])).astype(np.float32))
    Z = lambda *s: ag.param(np.zeros(s, np.float32))
    gcns = []
    for X in Xs:
        dims = [X.shape[1]] + list(hidden)
        gcns.append(dict(W=[P(dims[i], dims[i + 1]) for i in range(3)], c=P(dims[-1], 1), cb=Z(1)))
    M = len(Xs)
    V = dict(W1=P(2 ** M, 2 ** M), b1=Z(2 ** M), W2=P(2 ** M, 1), b2=Z(1))
    params = [w for g in gcns for w in g["W"] + [g["c"], g["cb"]]] + list(V.values())
    ytr_ = ytr.astype(np.float32)

    def view_logits():
        outs = []
        for X, A, g in zip(Xs, As, gcns):
            h = ag.Tensor(X)
            for W in g["W"]:
                h = ag.leaky_relu(A @ (h @ W), 0.25)
            outs.append((h @ g["c"] + g["cb"]).reshape(-1))
        return outs

    def vcdn(outs):
        probs = [ag.sigmoid(o) for o in outs]
        feats = None
        for pr in probs:
            pc = ag.concat([(1.0 - pr).reshape(-1, 1), pr.reshape(-1, 1)], axis=1)
            if feats is None:
                feats = pc
            else:
                k = feats.shape[1]
                feats = (feats.reshape(-1, k, 1) * pc.reshape(-1, 1, 2)).reshape(-1, 2 * k)
        h = ag.leaky_relu(feats @ V["W1"] + V["b1"], 0.25)
        return (h @ V["W2"] + V["b2"]).reshape(-1)

    opt = ag.Adam([w for g in gcns for w in g["W"] + [g["c"], g["cb"]]], lr=lr, weight_decay=5e-4)
    tr = np.arange(ntr)
    for _ in range(epochs_pre):
        opt.zero_grad()
        loss = sum((ag.bce_with_logits(o[tr], ytr_) for o in view_logits()), ag.Tensor(np.float32(0)))
        loss.backward()
        opt.step()
    opt = ag.Adam(params, lr=lr, weight_decay=5e-4)
    for _ in range(epochs):
        opt.zero_grad()
        outs = view_logits()
        loss = ag.bce_with_logits(vcdn(outs)[tr], ytr_)
        loss = loss + sum((ag.bce_with_logits(o[tr], ytr_) for o in outs), ag.Tensor(np.float32(0)))
        loss.backward()
        opt.step()
    out = vcdn(view_logits()).data[ntr:]
    return 1 / (1 + np.exp(-out.astype(np.float64))), None
