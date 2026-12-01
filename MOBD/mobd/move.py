"""MOVE: multi-omics variational embedding with cross-modal coherence.

Modality-specific encoders q_phi^(m)(z | x^(m)) are combined by a
product-of-experts (including the N(0, I) prior expert) into a shared latent
z_s; modality-specific decoders p_theta^(m)(x^(m) | z) reconstruct each block.

    L_MOVE  = sum_m [ -E_q log p(x^(m)|z) + beta_KL * KL(q^(m) || p(z)) ]
    L_total = L_MOVE + lambda_cross * sum_{m<m'} || mu^(m) - mu^(m') ||^2
"""
import numpy as np

from . import autograd as ag


class MOVE:
    def __init__(self, dims, latent=16, hidden=64, beta_kl=1.5, lambda_cross=0.1, lr=1e-3,
                 weight_decay=1e-5, epochs=300, batch_size=32, patience=20, seed=0, dtype=np.float32):
        self.dims, self.l, self.beta, self.lc = list(dims), latent, beta_kl, lambda_cross
        self.lr, self.wd, self.epochs, self.bs, self.patience = lr, weight_decay, epochs, batch_size, patience
        self.rng = np.random.default_rng(seed)
        self.dtype = dtype
        r = self.rng
        P = lambda *s: ag.param((r.normal(0, 1, s) / np.sqrt(s[0])).astype(dtype))
        Z = lambda *s: ag.param(np.zeros(s, dtype=dtype))
        self.enc, self.dec = [], []
        for d in self.dims:
            self.enc.append(dict(W1=P(d, hidden), b1=Z(hidden), Wm=P(hidden, latent), bm=Z(latent),
                                 Wv=P(hidden, latent), bv=Z(latent)))
            self.dec.append(dict(W1=P(latent, hidden), b1=Z(hidden), W2=P(hidden, d), b2=Z(d)))
        self.params = [v for blk in self.enc + self.dec for v in blk.values()]

    def _encode(self, xs):
        mus, lvs = [], []
        for x, e in zip(xs, self.enc):
            h = ag.tanh(ag.Tensor(x.astype(self.dtype)) @ e["W1"] + e["b1"])
            mus.append(h @ e["Wm"] + e["bm"])
            lvs.append(h @ e["Wv"] + e["bv"])
        # product of experts with the standard normal prior expert
        prec = [ag.exp(-lv) for lv in lvs]
        T = 1.0
        num = 0.0
        for mu, t in zip(mus, prec):
            T = t + T
            num = mu * t + num
        mu = num / T
        var = 1.0 / T
        return mu, var, mus, lvs

    def _loss(self, xs, train=True):
        mu, var, mus, lvs = self._encode(xs)
        n = xs[0].shape[0]
        eps = self.rng.normal(0, 1, mu.shape).astype(self.dtype) if train else 0.0
        z = mu + (var ** 0.5) * eps
        rec = 0.0
        for x, d in zip(xs, self.dec):
            xh = ag.tanh(z @ d["W1"] + d["b1"]) @ d["W2"] + d["b2"]
            rec = ((xh - ag.Tensor(x.astype(self.dtype))) ** 2).sum() * (0.5 / n) + rec
        kl = 0.0
        for m, lv in zip(mus, lvs):
            kl = (ag.exp(lv) + m * m - 1.0 - lv).sum() * (0.5 / n) + kl
        cross = 0.0
        for a in range(len(mus)):
            for b in range(a + 1, len(mus)):
                cross = ((mus[a] - mus[b]) ** 2).sum() * (1.0 / n) + cross
        return rec + self.beta * kl + self.lc * cross

    def fit(self, xs, xs_val=None):
        opt = ag.Adam(self.params, lr=self.lr, weight_decay=self.wd)
        n = xs[0].shape[0]
        best, best_state, wait = np.inf, None, 0
        for ep in range(self.epochs):
            perm = self.rng.permutation(n)
            for i in range(0, n, self.bs):
                idx = perm[i:i + self.bs]
                opt.zero_grad()
                loss = self._loss([x[idx] for x in xs])
                loss.backward()
                opt.step()
            ag.free_memory()
            if xs_val is not None:
                vl = float(self._loss(xs_val, train=False).data)
                if vl < best - 1e-4:
                    best, wait, best_state = vl, 0, [p.data.copy() for p in self.params]
                else:
                    wait += 1
                    if wait >= self.patience:
                        break
        if best_state is not None:
            for p, d in zip(self.params, best_state):
                p.data = d
        return self

    def transform(self, xs):
        mu, _, _, _ = self._encode(xs)
        return mu.data.astype(np.float64)
