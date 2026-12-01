"""Simulation design with known (gold-standard) main effects and interactions."""
import numpy as np


def simulate(n=360, p_per=(150, 150, 150), n_modules=10, per_mod=5, loading=0.7,
             n_main=8, n_int=5, main_effect=0.8, int_effect=1.2, intercept=0.0, seed=0):
    """Three-modality data with latent cross-omics modules.

    Each module has `per_mod` features in every modality loading on a shared
    module factor (cross-omics co-regulation).  Main-effect features lie in
    modules 0-3; interacting pairs are cross-modal pairs inside modules 4-8 and
    have no marginal main effect (pure epistasis-like terms).  Returns X, y,
    modality, true main-effect indices, true interaction pairs."""
    rng = np.random.default_rng(seed)
    M = len(p_per)
    p = sum(p_per)
    modality = np.concatenate([np.full(k, m) for m, k in enumerate(p_per)])
    offsets = np.concatenate([[0], np.cumsum(p_per)[:-1]])
    X = rng.normal(size=(n, p))
    F = rng.normal(size=(n, n_modules))
    modules = []
    for k in range(n_modules):
        idx = np.concatenate([offsets[m] + k * per_mod + np.arange(per_mod) for m in range(M)])
        X[:, idx] = loading * F[:, [k]] + np.sqrt(1 - loading ** 2) * rng.normal(size=(n, len(idx)))
        modules.append(idx)
    # main effects: 2 features per module (different modalities) in modules 0..3
    main = []
    for k in range(n_main // 2):
        ms = rng.choice(M, 2, replace=False)
        for m in ms:
            main.append(offsets[m] + k * per_mod + rng.integers(per_mod))
    main = np.array(main)
    beta = np.zeros(p)
    beta[main] = main_effect * rng.choice([-1, 1], len(main))
    # interactions: one cross-modal pair per module in modules 4..
    pairs = []
    for t in range(n_int):
        k = n_main // 2 + t
        m1, m2 = rng.choice(M, 2, replace=False)
        i = offsets[m1] + k * per_mod + rng.integers(per_mod)
        j = offsets[m2] + k * per_mod + rng.integers(per_mod)
        pairs.append(tuple(sorted((int(i), int(j)))))
    gam = int_effect * rng.choice([-1, 1], n_int)
    eta = intercept + X @ beta
    for (i, j), g in zip(pairs, gam):
        eta += g * (X[:, i] * X[:, j])
    y = rng.binomial(1, 1 / (1 + np.exp(-eta)))
    return dict(X=X, y=y, modality=modality, main=main, pairs=np.array(pairs), beta=beta, gamma=gam,
                bayes_eta=eta)
