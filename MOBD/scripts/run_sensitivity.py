"""One-at-a-time sensitivity analysis of MOBD hyper-parameters on the simulation design.

Usage: python scripts/run_sensitivity.py --reps 3 --out results/sensitivity.csv
"""
import argparse
import copy
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mobd.pipeline import MOBD, MOBDConfig  # noqa: E402
from mobd.simulate import simulate  # noqa: E402
from run_simulation import SIM, eval_selection  # noqa: E402

DOWNSTREAM = {"latent": [8, 32], "beta_kl": [0.5, 3.0], "lambda_cross": [0.0, 1.0],
              "att_keep_quantile": [0.0, 0.75], "n_interactions": [25, 100]}
SELECTION = {"kappa": [0.0, 0.25, 0.75], "chaos_r": [3.7, 3.9], "B": [10, 40]}
FULL = {"k_neighbors": [4, 16], "heads": [2, 8]}
DEFAULTS = MOBDConfig()


def split(y, rep):
    rng = np.random.default_rng(rep)
    tr, te = [], []
    for c in (0, 1):
        idx = rng.permutation(np.flatnonzero(y == c))
        k = int(round(len(idx) * 2 / 3))
        tr += list(idx[:k])
        te += list(idx[k:])
    return np.array(tr), np.array(te)


def run_rep(rep):
    d = simulate(seed=1000 + rep, **SIM)
    X, y, mod = d["X"], d["y"], d["modality"]
    p = X.shape[1]
    tr, te = split(y, rep)
    rows = []

    def record(m, D, param, value, sel_kw=None):
        sel = m.fit_selection(D, y[tr], **(sel_kw or {}))
        r = eval_selection(m, sel, D, y[te], m.transform(X[te]), d["main"], d["pairs"], p)
        rows.append(dict(rep=rep, param=param, value=value, **r))

    m = MOBD(MOBDConfig(seed=rep))
    D = m.fit_representation(X[tr], y[tr], mod)
    record(m, D, "default", "default")
    for prm, vals in DOWNSTREAM.items():
        for v in vals:
            D2 = m.refit_downstream(**{prm: v})
            record(m, D2, prm, v)
        m.refit_downstream(**{prm: getattr(DEFAULTS, prm)})
    D = m.refit_downstream()
    for prm, vals in SELECTION.items():
        for v in vals:
            setattr(m.cfg, prm, v)
            record(m, D, prm, v)
        setattr(m.cfg, prm, getattr(DEFAULTS, prm))
    for prm, vals in FULL.items():
        for v in vals:
            m2 = MOBD(MOBDConfig(seed=rep, **{prm: v}))
            D2 = m2.fit_representation(X[tr], y[tr], mod)
            record(m2, D2, prm, v)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--out", default="results/sensitivity.csv")
    a = ap.parse_args()
    allrows = []
    for rep in range(a.start, a.start + a.reps):
        t = time.time()
        allrows += run_rep(rep)
        pd.DataFrame(allrows).to_csv(a.out, index=False)
        print(f"rep {rep} done in {time.time() - t:.0f}s", flush=True)
