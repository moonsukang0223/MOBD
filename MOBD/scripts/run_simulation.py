"""Simulation study with gold-standard main effects and interactions.

Usage: python scripts/run_simulation.py --reps 20 --out results/simulation.csv
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mobd import baselines as bl  # noqa: E402
from mobd.metrics import average_precision, classification, selection  # noqa: E402
from mobd.pipeline import MOBD, MOBDConfig  # noqa: E402
from mobd.simulate import simulate  # noqa: E402

SIM = dict(n=500, p_per=(150, 150, 150), loading=0.6, main_effect=1.0, int_effect=1.0)


def eval_selection(model, sel, D, y_te, Xte_D, truth_main, truth_pairs, p):
    """Metrics for an MOBD-type selector."""
    out = classification(y_te, sel["model"].predict_proba(Xte_D))
    q, pv = sel["q"], sel["p"]
    s = sel["selected"]
    out.update({f"main_{k}": v for k, v in selection(s[s < p], truth_main, p).items()})
    out["main_AP"] = average_precision(-np.log10(pv[:p] + 1e-300) + 1e-3 * np.abs(sel["model"].coef_[:p]),
                                       np.isin(np.arange(p), truth_main), len(truth_main))
    # interactions
    tp = set(map(tuple, truth_pairs))
    inter = [tuple(sorted(x)) for x in model.inter_pairs_]
    is_true = np.array([x in tp for x in inter])
    sint = s[(s >= p) & (s < p + len(inter))] - p
    tpi = is_true[sint].sum() if len(sint) else 0
    out["int_n_sel"] = len(sint)
    out["int_TPR"] = tpi / len(tp)
    out["int_precision"] = tpi / len(sint) if len(sint) else np.nan
    out["int_AP"] = average_precision(-np.log10(pv[p:] + 1e-300) + 1e-3 * np.abs(sel["model"].coef_[p:p + len(inter)]),
                                      is_true, len(tp))
    out["int_in_candidates"] = int(is_true.sum())
    return out


def run_rep(rep, cfg_over=None, baselines=True, ablations=True, sim_over=None):
    simkw = dict(SIM, **(sim_over or {}))
    d = simulate(seed=1000 + rep, **simkw)
    X, y, mod = d["X"], d["y"], d["modality"]
    n, p = X.shape
    rng = np.random.default_rng(rep)
    # stratified 2/3 - 1/3 split
    tr, te = [], []
    for c in (0, 1):
        idx = rng.permutation(np.flatnonzero(y == c))
        k = int(round(len(idx) * 2 / 3))
        tr += list(idx[:k])
        te += list(idx[k:])
    tr, te = np.array(tr), np.array(te)
    rows = []

    def add(method, metrics, t):
        rows.append(dict(rep=rep, method=method, time=t, **metrics))

    cfg = MOBDConfig(seed=rep, **(cfg_over or {}))
    t = time.time()
    m = MOBD(cfg)
    D = m.fit_representation(X[tr], y[tr], mod)
    Dte = m.transform(X[te])
    t_rep = time.time() - t
    n_main_int = p + len(m.inter_pairs_)
    t = time.time()
    sel = m.fit_selection(D, y[tr])
    add("MOBD (proposed)", eval_selection(m, sel, D, y[te], Dte, d["main"], d["pairs"], p), t_rep + time.time() - t)
    # gold-standard interaction ranking diagnostics (graph-level)
    tp = set(map(tuple, d["pairs"]))
    ist = np.array([tuple(x) in tp for x in m.pairs_])
    rows[-1]["graph_pairs_true"] = int(ist.sum())
    if m.gat is not None:
        rows[-1]["AP_attention_only"] = average_precision(m.pair_attention_, ist, len(tp))
    rows[-1]["AP_diffcorr_only"] = average_precision(m.diffcorr_z_, ist, len(tp))
    rows[-1]["AP_gat_screen"] = average_precision(np.where(np.isfinite(m.pair_rank_score_), m.pair_rank_score_, -1e9), ist, len(tp))
    if ablations:
        for name, kw in [("w/o chaos penalty (kappa=0)", dict(kappa=0.0)),
                         ("uniform random weights (randomized lasso)", dict(weights="uniform"))]:
            t = time.time()
            s2 = m.fit_selection(D, y[tr], **kw)
            add(name, eval_selection(m, s2, D, y[te], Dte, d["main"], d["pairs"], p), t_rep + time.time() - t)
        # w/o MOVE latent factors
        t = time.time()
        s3 = m.fit_selection(D[:, :n_main_int], y[tr])
        add("w/o MOVE", eval_selection(m, s3, D[:, :n_main_int], y[te], Dte[:, :n_main_int], d["main"], d["pairs"], p),
            t_rep + time.time() - t)
        # w/o interaction terms
        t = time.time()
        keep = np.r_[np.arange(p), np.arange(n_main_int, D.shape[1])]
        from mobd.chaos_en import ChaosElasticNet
        en = ChaosElasticNet(kappa=cfg.kappa, B=cfg.B, seed=rep).fit(D[:, keep], y[tr])
        r = classification(y[te], en.predict_proba(Dte[:, keep]))
        add("w/o interaction terms", r, t_rep + time.time() - t)
        # w/o GAT
        t = time.time()
        m2 = MOBD(MOBDConfig(seed=rep, use_gat=False, **(cfg_over or {})))
        D2 = m2.fit_representation(X[tr], y[tr], mod)
        s4 = m2.fit_selection(D2, y[tr])
        add("w/o GAT", eval_selection(m2, s4, D2, y[te], m2.transform(X[te]), d["main"], d["pairs"], p), time.time() - t)
    if baselines:
        truth = np.isin(np.arange(p), d["main"])
        for name, f in [("Lasso-LR", bl.lasso_lr), ("ElasticNet-LR", bl.elasticnet_lr), ("Random forest", bl.random_forest),
                        ("SVM (RBF)", bl.svm_rbf), ("MLP", bl.mlp)]:
            t = time.time()
            prob, imp = f(X[tr], y[tr], X[te], seed=rep)
            r = classification(y[te], prob)
            if imp is not None:
                r["main_AP"] = average_precision(imp, truth, truth.sum())
                if name in ("Lasso-LR", "ElasticNet-LR"):
                    r.update({f"main_{k}": v for k, v in selection(np.flatnonzero(imp > 0), d["main"], p).items()})
            add(name, r, time.time() - t)
        t = time.time()
        blocks = [X[:, mod == k] for k in np.unique(mod)]
        prob, _ = bl.mogonet([b[tr] for b in blocks], y[tr], [b[te] for b in blocks], seed=rep)
        add("MOGONET", classification(y[te], prob), time.time() - t)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--out", default="results/simulation.csv")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    allrows = []
    for rep in range(a.start, a.start + a.reps):
        t = time.time()
        allrows += run_rep(rep)
        pd.DataFrame(allrows).to_csv(a.out, index=False)
        print(f"rep {rep} done in {time.time() - t:.0f}s", flush=True)
