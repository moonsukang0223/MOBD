"""End-to-end MOBD pipeline: graph -> GAT -> MOVE -> chaos-ElasticNet -> Storey FDR."""
from dataclasses import dataclass, field

import numpy as np

from .chaos_en import ChaosElasticNet, permutation_pvalues
from .fdr import qvalues
from .gat import MaskedGAT
from .graph import build_feature_graph, undirected_pairs
from .move import MOVE


@dataclass
class MOBDConfig:
    # graph
    k_neighbors: int = 8
    min_abs_corr: float = 0.2
    # GAT
    use_gat: bool = True
    heads: int = 4
    hidden: int = 4
    gat_epochs: int = 100
    gat_lr: float = 1e-2
    att_keep_quantile: float = 0.0  # optional: prune graph pairs whose mean attention is below this quantile
    # interactions
    n_interactions: int = 50
    # MOVE
    use_move: bool = True
    latent: int = 16
    beta_kl: float = 1.5
    lambda_cross: float = 0.1
    move_epochs: int = 300
    # optimisation (shared)
    lr: float = 1e-3
    weight_decay: float = 1e-5
    val_frac: float = 0.2
    # sparse regression
    kappa: float = 0.5
    chaos_r: float = 4.0
    weights: str = "chaos"  # 'chaos' | 'uniform'
    B: int = 20
    B_split: int = 50
    inference: str = "permutation"  # 'permutation' (pooled null, Storey & Tibshirani 2003) | 'multisplit'
    n_perm: int = 20
    alphas: tuple = (0.2, 0.5, 0.8)
    q_threshold: float = 0.05
    seed: int = 0
    verbose: bool = False


def _std(A, mu=None, sd=None):
    if mu is None:
        mu, sd = A.mean(0), A.std(0) + 1e-8
    return (A - mu) / sd, mu, sd


class MOBD:
    def __init__(self, config: MOBDConfig = None, **kw):
        self.cfg = config or MOBDConfig()
        for k, v in kw.items():
            setattr(self.cfg, k, v)

    # ------------------------------------------------------------ stage 1-2
    def fit_representation(self, X, y, modality, feature_names=None, prior_edges=None):
        c = self.cfg
        self.modality = np.asarray(modality)
        self.names = list(feature_names) if feature_names is not None else [f"f{i}" for i in range(X.shape[1])]
        Xs, self.mu_, self.sd_ = _std(X)
        self.src, self.dst = build_feature_graph(Xs, c.k_neighbors, c.min_abs_corr, prior_edges)
        self.pairs_ = undirected_pairs(self.src, self.dst)
        rng = np.random.default_rng(c.seed)
        idx = rng.permutation(len(y))
        nv = int(c.val_frac * len(y))
        va, tr = idx[:nv], idx[nv:]
        self.diffcorr_z_ = self._diffcorr(Xs, y)
        if c.use_gat:
            # label-free masked-node GAT: no outcome information enters the representation
            self.gat = MaskedGAT(X.shape[1], self.modality, self.src, self.dst, heads=c.heads, hidden=c.hidden,
                                 lr=c.gat_lr, weight_decay=c.weight_decay, epochs=c.gat_epochs, seed=c.seed)
            self.gat.fit(Xs)
            R = self.gat.transform(Xs)
            A, _ = self.gat.edge_effects(Xs)
            key = {(i, j): e for e, (i, j) in enumerate(zip(self.gat.src, self.gat.dst))}
            self.pair_attention_ = np.array([0.5 * (A[key[(i, j)]] + A[key[(j, i)]]) for i, j in self.pairs_])
        else:
            self.gat = None
            R = Xs.copy()
        self._cache = (Xs, R, y, tr, va)
        return self._downstream()

    def _downstream(self):
        """Interaction screening, MOVE and design matrix (re-runnable for sensitivity analysis)."""
        c = self.cfg
        Xs, R, y, tr, va = self._cache
        if self.gat is not None:
            keep = self.pair_attention_ >= np.quantile(self.pair_attention_, c.att_keep_quantile)
            score = np.where(keep, self.diffcorr_z_, -np.inf)
        else:
            score = self.diffcorr_z_.copy()
        self.pair_rank_score_ = score
        top = np.argsort(-score)[: c.n_interactions]
        self.inter_pairs_ = self.pairs_[top]
        self.R_mu_, self.R_sd_ = R.mean(0), R.std(0) + 1e-8
        R = (R - self.R_mu_) / self.R_sd_
        if c.use_move:
            blocks = [R[:, self.modality == m] for m in np.unique(self.modality)]
            self.move = MOVE([b.shape[1] for b in blocks], latent=c.latent, beta_kl=c.beta_kl,
                             lambda_cross=c.lambda_cross, lr=c.lr, weight_decay=c.weight_decay,
                             epochs=c.move_epochs, seed=c.seed)
            self.move.fit([b[tr] for b in blocks], [b[va] for b in blocks])
        else:
            self.move = None
        D, self.design_names_ = self._design(Xs, R, fit=True)
        return D

    def refit_downstream(self, **changes):
        """Re-run screening/MOVE/design with modified settings, reusing graph + GAT."""
        for k, v in changes.items():
            setattr(self.cfg, k, v)
        return self._downstream()

    def _diffcorr(self, Xs, y):
        """|Fisher-z statistic| for class-specific correlation difference of each graph pair."""
        def corr(A):
            return (A - A.mean(0)) / (A.std(0) + 1e-8)
        A1, A0 = corr(Xs[y == 1]), corr(Xs[y == 0])
        i, j = self.pairs_[:, 0], self.pairs_[:, 1]
        r1 = np.clip((A1[:, i] * A1[:, j]).mean(0), -0.999, 0.999)
        r0 = np.clip((A0[:, i] * A0[:, j]).mean(0), -0.999, 0.999)
        se = np.sqrt(1 / max((y == 1).sum() - 3, 1) + 1 / max((y == 0).sum() - 3, 1))
        return np.abs(np.arctanh(r1) - np.arctanh(r0)) / se

    def _design(self, Xs, R, fit=False):
        i, j = self.inter_pairs_[:, 0], self.inter_pairs_[:, 1]
        I = Xs[:, i] * Xs[:, j]
        if fit:
            self.I_mu_, self.I_sd_ = I.mean(0), I.std(0) + 1e-8
        I = (I - self.I_mu_) / self.I_sd_
        # main-effect hypotheses are about the measured features (Xs); the GAT-refined
        # representation R enters through the MOVE latent factors
        parts, names = [Xs, I], list(self.names) + [f"{self.names[a]}*{self.names[b]}" for a, b in self.inter_pairs_]
        if self.move is not None:
            blocks = [R[:, self.modality == m] for m in np.unique(self.modality)]
            Z = self.move.transform(blocks)
            if fit:
                self.Z_mu_, self.Z_sd_ = Z.mean(0), Z.std(0) + 1e-8
            Z = (Z - self.Z_mu_) / self.Z_sd_
            parts.append(Z)
            names += [f"z{k + 1}" for k in range(Z.shape[1])]
        return np.hstack(parts), names

    def transform(self, X):
        Xs = (X - self.mu_) / self.sd_
        R = self.gat.transform(Xs) if self.gat is not None else Xs.copy()
        R = (R - self.R_mu_) / self.R_sd_
        D, _ = self._design(Xs, R)
        return D

    # ------------------------------------------------------------ stage 3-4
    def fit_selection(self, D, y, kappa=None, weights=None, compute_pvalues=True):
        c = self.cfg
        en = ChaosElasticNet(kappa=c.kappa if kappa is None else kappa, r=c.chaos_r, B=c.B, B_split=c.B_split,
                             weights=c.weights if weights is None else weights, alphas=c.alphas, seed=c.seed)
        en.fit(D, y)
        res = {"model": en}
        if compute_pvalues:
            if c.inference == "multisplit":
                p = en.pvalues(D, y)
                freq = en.sel_freq_
            else:
                p, _, freq = permutation_pvalues(en, D, y, n_perm=c.n_perm, seed=c.seed)
            n_hyp = len(self.names) + len(self.inter_pairs_)  # latent dims are not hypotheses
            q, pi0 = qvalues(p[:n_hyp])
            res.update(p=p[:n_hyp], q=q, pi0=pi0, sel_freq=freq[:n_hyp],
                       selected=np.flatnonzero(q < c.q_threshold))
        return res

    def fit(self, X, y, modality, feature_names=None, prior_edges=None):
        D = self.fit_representation(X, y, modality, feature_names, prior_edges)
        self.sel_ = self.fit_selection(D, y)
        self.en_ = self.sel_["model"]
        return self

    def predict_proba(self, X):
        return self.en_.predict_proba(self.transform(X))

    def results_table(self):
        import pandas as pd
        n_main = len(self.names)
        n_hyp = len(self.sel_["q"])
        df = pd.DataFrame({
            "feature": self.design_names_[:n_hyp],
            "type": ["main"] * n_main + ["interaction"] * (n_hyp - n_main),
            "coef": self.en_.coef_[:n_hyp],
            "sel_freq": self.sel_["sel_freq"],
            "p": self.sel_["p"],
            "q": self.sel_["q"],
        })
        return df.sort_values(["q", "p"]).reset_index(drop=True)
