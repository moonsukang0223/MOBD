"""Construction of the multi-omics feature graph used as GAT input."""
import numpy as np


def build_feature_graph(X, k=8, min_abs_corr=0.2, prior_edges=None, self_loops=True):
    """Sparse feature-feature graph from training data only.

    Each feature is linked to its `k` most strongly (absolute Pearson) correlated
    features, provided |r| >= `min_abs_corr`; edges listed in `prior_edges`
    (e.g. curated PPI or miRNA-target pairs) are always added.  The graph is
    symmetrised.  Returns (src, dst) arrays where messages flow dst -> src.
    """
    Xc = (X - X.mean(0)) / (X.std(0) + 1e-8)
    C = (Xc.T @ Xc) / X.shape[0]
    np.fill_diagonal(C, 0.0)
    A = np.abs(C)
    p = A.shape[0]
    rows, cols = [], []
    nn = np.argsort(-A, axis=1)[:, :k]
    for i in range(p):
        for j in nn[i]:
            if A[i, j] >= min_abs_corr:
                rows.append(i)
                cols.append(j)
    if prior_edges is not None:
        for i, j in prior_edges:
            rows.append(i)
            cols.append(j)
    E = set()
    for i, j in zip(rows, cols):
        if i != j:
            E.add((i, j))
            E.add((j, i))
    if self_loops:
        for i in range(p):
            E.add((i, i))
    E = np.array(sorted(E))
    return E[:, 0], E[:, 1]


def undirected_pairs(src, dst):
    """Unique unordered non-self pairs (i<j) of an edge list."""
    m = src < dst
    return np.stack([src[m], dst[m]], 1)
