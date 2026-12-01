"""Real-data analysis on the public ROSMAP multi-omics benchmark (mRNA, DNA methylation,
miRNA; 351 subjects, AD vs normal control) distributed with MOGONET
(https://github.com/txWang/MOGONET/tree/main/ROSMAP).

Usage:
  python scripts/run_rosmap.py --data /path/to/MOGONET/ROSMAP --mode split
  python scripts/run_rosmap.py --data /path/to/MOGONET/ROSMAP --mode cv --folds 5 --repeats 2
  python scripts/run_rosmap.py --data /path/to/MOGONET/ROSMAP --mode full
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mobd import baselines as bl  # noqa: E402
from mobd.chaos_en import ChaosElasticNet  # noqa: E402
from mobd.metrics import classification  # noqa: E402
from mobd.pipeline import MOBD, MOBDConfig  # noqa: E402

OMICS = {1: "mRNA", 2: "methylation", 3: "miRNA"}


def load(path):
    Xtr, Xte, names, mod = [], [], [], []
    for k in (1, 2, 3):
        a = np.loadtxt(os.path.join(path, f"{k}_tr.csv"), delimiter=",")
        b = np.loadtxt(os.path.join(path, f"{k}_te.csv"), delimiter=",")
        f = pd.read_csv(os.path.join(path, f"{k}_featname.csv"), header=None)[0].astype(str).tolist()
        Xtr.append(a)
        Xte.append(b)
        names += f
        mod += [k - 1] * a.shape[1]
    ytr = np.loadtxt(os.path.join(path, "labels_tr.csv"), delimiter=",").astype(int)
    yte = np.loadtxt(os.path.join(path, "labels_te.csv"), delimiter=",").astype(int)
    return np.hstack(Xtr), ytr, np.hstack(Xte), yte, names, np.array(mod)


def evaluate_all(Xtr, ytr, Xte, yte, mod, names, seed, cfg_over=None, ablations=True):
    rows, feats = [], None
    t = time.time()
    m = MOBD(MOBDConfig(seed=seed, **(cfg_over or {})))
    D = m.fit_representation(Xtr, ytr, mod, names)
    Dte = m.transform(Xte)
    t_rep = time.time() - t
    sel = m.fit_selection(D, ytr)
    m.sel_, m.en_ = sel, sel["model"]
    r = classification(yte, sel["model"].predict_proba(Dte))
    r.update(n_selected=len(sel["selected"]), time=time.time() - t)
    rows.append(dict(method="MOBD (proposed)", **r))
    feats = m.results_table()
    if ablations:
        n_hyp = len(m.names) + len(m.inter_pairs_)
        for name, kw in [("w/o chaos penalty (kappa=0)", dict(kappa=0.0)),
                         ("uniform random weights (randomized lasso)", dict(weights="uniform"))]:
            s = m.fit_selection(D, ytr, **kw)
            rows.append(dict(method=name, n_selected=len(s["selected"]),
                             **classification(yte, s["model"].predict_proba(Dte))))
        en = ChaosElasticNet(kappa=m.cfg.kappa, B=m.cfg.B, seed=seed).fit(D[:, :n_hyp], ytr)
        rows.append(dict(method="w/o MOVE", **classification(yte, en.predict_proba(Dte[:, :n_hyp]))))
        keep = np.r_[np.arange(len(m.names)), np.arange(n_hyp, D.shape[1])]
        en = ChaosElasticNet(kappa=m.cfg.kappa, B=m.cfg.B, seed=seed).fit(D[:, keep], ytr)
        rows.append(dict(method="w/o interaction terms", **classification(yte, en.predict_proba(Dte[:, keep]))))
        m2 = MOBD(MOBDConfig(seed=seed, use_gat=False, **(cfg_over or {})))
        D2 = m2.fit_representation(Xtr, ytr, mod, names)
        en = ChaosElasticNet(kappa=m2.cfg.kappa, B=m2.cfg.B, seed=seed).fit(D2, ytr)
        rows.append(dict(method="w/o GAT", **classification(yte, en.predict_proba(m2.transform(Xte)))))
    for name, f in [("Lasso-LR", bl.lasso_lr), ("ElasticNet-LR", bl.elasticnet_lr), ("Random forest", bl.random_forest),
                    ("SVM (RBF)", bl.svm_rbf), ("MLP", bl.mlp)]:
        t = time.time()
        prob, imp = f(Xtr, ytr, Xte, seed=seed)
        r = classification(yte, prob)
        if name in ("Lasso-LR", "ElasticNet-LR"):
            r["n_selected"] = int((imp > 0).sum())
        rows.append(dict(method=name, time=time.time() - t, **r))
    t = time.time()
    blocks = [np.flatnonzero(mod == k) for k in np.unique(mod)]
    prob, _ = bl.mogonet([Xtr[:, b] for b in blocks], ytr, [Xte[:, b] for b in blocks], seed=seed)
    rows.append(dict(method="MOGONET", time=time.time() - t, **classification(yte, prob)))
    return rows, feats, m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--mode", choices=["split", "cv", "full"], default="split")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--fold_start", type=int, default=0)
    ap.add_argument("--fold_end", type=int, default=10**6)
    ap.add_argument("--outdir", default="results")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    Xtr, ytr, Xte, yte, names, mod = load(a.data)
    if a.mode == "split":
        rows, feats, m = evaluate_all(Xtr, ytr, Xte, yte, mod, names, seed=0)
        pd.DataFrame(rows).to_csv(os.path.join(a.outdir, "rosmap_split.csv"), index=False)
        feats.to_csv(os.path.join(a.outdir, "rosmap_split_features.csv"), index=False)
        print(pd.DataFrame(rows).round(3).to_string())
    elif a.mode == "cv":
        X, y = np.vstack([Xtr, Xte]), np.r_[ytr, yte]
        rskf = RepeatedStratifiedKFold(n_splits=a.folds, n_repeats=a.repeats, random_state=2026)
        allrows, sel = [], []
        for f, (tr, te) in enumerate(rskf.split(X, y)):
            if not (a.fold_start <= f < a.fold_end):
                continue
            t = time.time()
            rows, feats, _ = evaluate_all(X[tr], y[tr], X[te], y[te], mod, names, seed=f)
            for r in rows:
                r["fold"] = f
            allrows += rows
            feats["fold"] = f
            sel.append(feats)
            tag = f"_{a.fold_start}" if a.fold_start else ""
            pd.DataFrame(allrows).to_csv(os.path.join(a.outdir, f"rosmap_cv{tag}.csv"), index=False)
            pd.concat(sel).to_csv(os.path.join(a.outdir, f"rosmap_cv_features{tag}.csv"), index=False)
            print(f"fold {f} done in {time.time() - t:.0f}s", flush=True)
    else:
        X, y = np.vstack([Xtr, Xte]), np.r_[ytr, yte]
        m = MOBD(MOBDConfig(seed=0, n_perm=50))
        m.fit(X, y, mod, names)
        m.results_table().to_csv(os.path.join(a.outdir, "rosmap_full_features.csv"), index=False)
        pd.DataFrame({"i": m.names_arr if hasattr(m, "names_arr") else [m.names[i] for i in m.pairs_[:, 0]],
                      "j": [m.names[j] for j in m.pairs_[:, 1]],
                      "attention": m.pair_attention_, "diffcorr_z": m.diffcorr_z_,
                      "screened": np.isin(np.arange(len(m.pairs_)), np.argsort(-m.pair_rank_score_)[:m.cfg.n_interactions])
                      }).to_csv(os.path.join(a.outdir, "rosmap_full_graph.csv"), index=False)
        Xs = (X - m.mu_) / m.sd_
        R = (m.gat.transform(Xs) - m.R_mu_) / m.R_sd_
        Z = m.move.transform([R[:, mod == k] for k in np.unique(mod)])
        pd.DataFrame(Z, columns=[f"z{k + 1}" for k in range(Z.shape[1])]).assign(label=y).to_csv(
            os.path.join(a.outdir, "rosmap_full_latent.csv"), index=False)
        print(m.results_table().head(30).to_string())
