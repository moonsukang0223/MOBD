"""Selection stability of chaos vs. uniform-random vs. no perturbation (kappa=0).

For each simulated data set, two disjoint random halves of the training data are
analysed separately; the ensemble selection set {j : selection frequency >= 0.5}
at the one-standard-error lambda is compared by the Jaccard index, and against
the truth (TPR, FDP).
Usage: python scripts/run_stability.py --reps 20 --out results/stability.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mobd.chaos_en import ChaosElasticNet, cv_select  # noqa: E402
from mobd.metrics import jaccard, selection  # noqa: E402
from mobd.pipeline import MOBD, MOBDConfig  # noqa: E402
from mobd.simulate import simulate  # noqa: E402
from run_simulation import SIM  # noqa: E402

VARIANTS = {"chaos (kappa=0.5)": dict(kappa=0.5, weights="chaos"),
            "uniform random (kappa=0.5)": dict(kappa=0.5, weights="uniform"),
            "no perturbation (kappa=0)": dict(kappa=0.0, weights="chaos")}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--out", default="results/stability.csv")
    a = ap.parse_args()
    rows = []
    for rep in range(a.reps):
        d = simulate(seed=1000 + rep, **SIM)
        X, y, mod = d["X"], d["y"], d["modality"]
        p = X.shape[1]
        m = MOBD(MOBDConfig(seed=rep, use_gat=False, use_move=False))
        D = m.fit_representation(X, y, mod)
        truth = list(d["main"]) + [p + k for k, pq in enumerate(m.inter_pairs_) if tuple(pq) in set(map(tuple, d["pairs"]))]
        rng = np.random.default_rng(rep)
        perm = rng.permutation(len(y))
        halves = [perm[: len(y) // 2], perm[len(y) // 2:]]
        for name, kw in VARIANTS.items():
            sets = []
            for h, idx in enumerate(halves):
                al, lam, l1 = cv_select(D[idx], y[idx], seed=rep)
                en = ChaosElasticNet(alpha=al, lam=l1, B=20, seed=rep + h, **kw).fit(D[idx], y[idx])
                s = np.flatnonzero(en.sel_freq_ >= 0.5)
                sets.append(s)
                r = selection(s, truth, D.shape[1])
                rows.append(dict(rep=rep, variant=name, half=h, n_sel=r["n_sel"], TPR=r["TPR"], FDP=r["FDP"]))
            rows.append(dict(rep=rep, variant=name, half="both", jaccard=jaccard(*sets)))
        pd.DataFrame(rows).to_csv(a.out, index=False)
        print("rep", rep, flush=True)
