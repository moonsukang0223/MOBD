"""Storey's q-values (Storey 2002; Storey & Tibshirani 2003)."""
import numpy as np


def pi0_estimate(p, lambdas=np.arange(0.05, 0.96, 0.05)):
    """Smoother-free bootstrap-like estimate: median of pi0(lambda) over the upper
    lambda range, capped at 1 (conservative when many p-values equal 1)."""
    p = np.asarray(p)
    m = len(p)
    pi = np.array([np.mean(p > l) / (1 - l) for l in lambdas])
    return float(min(1.0, np.median(pi[lambdas >= 0.5])))


def qvalues(p, pi0=None):
    p = np.asarray(p, dtype=float)
    m = len(p)
    pi0 = pi0_estimate(p) if pi0 is None else pi0
    order = np.argsort(p)
    ps = p[order]
    q = pi0 * m * ps / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return out, pi0
