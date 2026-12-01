"""Graph attention network over the multi-omics feature graph.

Every omics feature (gene transcript, CpG site, miRNA, protein, ...) is a node
v_i.  For sample s the node input is h_i(s) = [x_si, e_i, onehot(m_i)], where
x_si is the measured value, e_i a learnable node embedding and m_i the omics
modality.  A K-head GAT layer (Velickovic et al., 2018) produces refined node
states h'_i(s); a residual read-out r_si = x_si + u^T h'_i(s) gives the
graph-refined feature values that are passed on to MOVE, and the sample-level
logit sum_i g_i r_si + b is used for supervised training.
"""
import numpy as np

from . import autograd as ag


class GAT:
    def __init__(self, n_nodes, modality, src, dst, heads=4, hidden=4, emb_dim=4,
                 lr=1e-3, weight_decay=1e-5, epochs=150, batch_size=32, patience=15,
                 seed=0, dtype=np.float32, verbose=False, version=2):
        self.p = n_nodes
        self.K, self.F = heads, hidden
        self.lr, self.wd, self.epochs, self.bs, self.patience = lr, weight_decay, epochs, batch_size, patience
        self.dtype, self.verbose = dtype, verbose
        self.rng = np.random.default_rng(seed)
        self.src, self.dst = np.asarray(src), np.asarray(dst)
        self.ei_src = ag.EdgeIndex(self.src, n_nodes)
        self.ei_dst = ag.EdgeIndex(self.dst, n_nodes)
        M = int(np.max(modality)) + 1
        self.onehot = np.eye(M, dtype=dtype)[np.asarray(modality)]
        r = self.rng
        sd = lambda *s: (r.normal(0, 1, s) / np.sqrt(s[0])).astype(dtype)
        self.emb = ag.param(r.normal(0, 0.1, (n_nodes, emb_dim)).astype(dtype))
        self.W0 = ag.param(r.normal(0, 1, (heads, hidden)).astype(dtype))
        self.Wz = ag.param(sd(emb_dim + M, heads * hidden))
        self.al = ag.param(sd(heads, hidden))
        self.ar = ag.param(sd(heads, hidden))
        # GATv2 (dynamic attention, Brody et al. 2022): separate source/target maps
        self.V0 = ag.param(r.normal(0, 1, (heads, hidden)).astype(dtype))
        self.Vz = ag.param(sd(emb_dim + M, heads * hidden))
        self.a2 = ag.param(sd(heads, hidden))
        self.version = version
        self.u = ag.param(np.zeros(heads * hidden, dtype=dtype))
        self.g = ag.param(r.normal(0, 0.01, n_nodes).astype(dtype))
        self.b = ag.param(np.zeros(1, dtype=dtype))
        self.params = [self.emb, self.W0, self.Wz, self.u, self.g, self.b]
        self.params += [self.V0, self.Vz, self.a2] if version == 2 else [self.al, self.ar]

    # ------------------------------------------------------------------ model
    def _forward(self, xb, return_attention=False):
        n, p, K, F = xb.shape[0], self.p, self.K, self.F
        x = ag.Tensor(xb.astype(self.dtype))
        Z = ag.concat([self.emb, ag.Tensor(self.onehot)], axis=1)
        Wh = x.reshape(n, p, 1, 1) * self.W0 + (Z @ self.Wz).reshape(1, p, K, F)
        if self.version == 2:
            # e_ij = a^T LeakyReLU(V h_i + W h_j): attention ranking depends jointly on (i, j)
            Vh = x.reshape(n, p, 1, 1) * self.V0 + (Z @ self.Vz).reshape(1, p, K, F)
            e = (ag.leaky_relu(ag.gather1(Vh, self.ei_src) + ag.gather1(Wh, self.ei_dst), 0.2) * self.a2).sum(-1)
        else:
            # original GAT: e_ij = LeakyReLU(a^T [W h_i || W h_j])
            s_l = (Wh * self.al).sum(-1)
            s_r = (Wh * self.ar).sum(-1)
            e = ag.leaky_relu(ag.gather1(s_l, self.ei_src) + ag.gather1(s_r, self.ei_dst), 0.2)
        m = ag.segment_max1_const(e.data, self.ei_src)
        ex = ag.exp(e - ag.Tensor(m[:, self.src]))
        den = ag.segment_sum1(ex, self.ei_src)
        alpha = ex / ag.gather1(den, self.ei_src)
        E = len(self.src)
        msg = alpha.reshape(n, E, K, 1) * ag.gather1(Wh, self.ei_dst)
        h = ag.elu(ag.segment_sum1(msg, self.ei_src)).reshape(n, p, K * F)
        r = x + h @ self.u
        logit = (r * self.g).sum(1) + self.b
        if return_attention:
            return r, logit, alpha
        return r, logit

    def _loss(self, xb, yb):
        _, logit = self._forward(xb)
        return ag.bce_with_logits(logit, yb)

    # --------------------------------------------------------------- training
    def fit(self, X, y, X_val=None, y_val=None):
        opt = ag.Adam(self.params, lr=self.lr, weight_decay=self.wd)
        n = X.shape[0]
        best, best_state, wait = np.inf, None, 0
        self.history = []
        for ep in range(self.epochs):
            perm = self.rng.permutation(n)
            for i in range(0, n, self.bs):
                idx = perm[i:i + self.bs]
                opt.zero_grad()
                loss = self._loss(X[idx], y[idx])
                loss.backward()
                opt.step()
            ag.free_memory()
            if X_val is not None:
                vl = float(self._loss(X_val, y_val).data)
                self.history.append(vl)
                if vl < best - 1e-4:
                    best, wait = vl, 0
                    best_state = [p.data.copy() for p in self.params]
                else:
                    wait += 1
                    if wait >= self.patience:
                        break
                if self.verbose and ep % 10 == 0:
                    print(f"  GAT epoch {ep} val loss {vl:.4f}")
        if best_state is not None:
            for p, d in zip(self.params, best_state):
                p.data = d
        return self

    # -------------------------------------------------------------- outputs
    def transform(self, X, batch=64):
        out = []
        for i in range(0, X.shape[0], batch):
            r, _ = self._forward(X[i:i + batch])
            out.append(r.data)
        return np.concatenate(out).astype(np.float64)

    def predict_logit(self, X, batch=64):
        out = []
        for i in range(0, X.shape[0], batch):
            _, l = self._forward(X[i:i + batch])
            out.append(l.data)
        return np.concatenate(out).astype(np.float64)

    def attention(self, X, y=None, batch=64):
        """Per-edge attention averaged over heads and samples.

        Returns dict with the overall mean and, if y is given, class-specific
        means (useful as a differential-attention interaction score)."""
        acc = np.zeros(len(self.src))
        acc_c = {0: np.zeros(len(self.src)), 1: np.zeros(len(self.src))}
        cnt = {0: 0, 1: 0}
        for i in range(0, X.shape[0], batch):
            _, _, a = self._forward(X[i:i + batch], return_attention=True)
            a = a.data.mean(-1)  # mean over heads -> (n, E)
            acc += a.sum(0)
            if y is not None:
                for c in (0, 1):
                    m = y[i:i + batch] == c
                    acc_c[c] += a[m].sum(0)
                    cnt[c] += m.sum()
        res = {"mean": acc / X.shape[0]}
        if y is not None:
            res["class0"] = acc_c[0] / max(cnt[0], 1)
            res["class1"] = acc_c[1] / max(cnt[1], 1)
        return res


class MaskedGAT:
    """Self-supervised masked-node graph attention network (GATv2 attention).

    Node i is reconstructed from its graph neighbours only (its own value is
    masked, so the target never leaks into the attention):

      e_ij^(k)   = a_k^T LeakyReLU( Q^(k) [e_i, onehot(m_i)] + x_sj w^(k) + K^(k) [e_j, onehot(m_j)] )
      alpha_ij^(k) = softmax_{j in N(i)} e_ij^(k)
      xhat_si    = b_i + (1/K) sum_k sum_{j in N(i)} alpha_ij^(k) s_j^(k) x_sj

    Trained label-free on all training samples it yields graph-refined
    features h'_si = (x_si + xhat_si)/2; trained separately within each
    phenotype class it yields class-specific attention maps whose contrast
    (differential attention) ranks candidate gene-gene interactions.
    """

    def __init__(self, n_nodes, modality, src, dst, heads=4, hidden=4, emb_dim=4, lr=1e-2,
                 weight_decay=1e-4, epochs=100, patience=10, batch_size=64, seed=0, dtype=np.float32):
        keep = np.asarray(src) != np.asarray(dst)
        self.src, self.dst = np.asarray(src)[keep], np.asarray(dst)[keep]
        self.p, self.K, self.F = n_nodes, heads, hidden
        self.lr, self.wd, self.epochs, self.patience, self.dtype = lr, weight_decay, epochs, patience, dtype
        self.bs = batch_size
        self.rng = np.random.default_rng(seed)
        self.ei_src = ag.EdgeIndex(self.src, n_nodes)
        self.ei_dst = ag.EdgeIndex(self.dst, n_nodes)
        M = int(np.max(modality)) + 1
        self.onehot = np.eye(M, dtype=dtype)[np.asarray(modality)]
        r = self.rng
        sd = lambda *s: (r.normal(0, 1, s) / np.sqrt(s[0])).astype(dtype)
        self.emb = ag.param(r.normal(0, 0.1, (n_nodes, emb_dim)).astype(dtype))
        self.Q = ag.param(sd(emb_dim + M, heads * hidden))
        self.Kz = ag.param(sd(emb_dim + M, heads * hidden))
        self.w = ag.param(r.normal(0, 1, (heads, hidden)).astype(dtype))
        self.a = ag.param(sd(heads, hidden))
        self.s = ag.param(np.zeros((n_nodes, heads), dtype=dtype))
        self.b = ag.param(np.zeros(n_nodes, dtype=dtype))
        self.params = [self.emb, self.Q, self.Kz, self.w, self.a, self.s, self.b]

    def _forward(self, xb):
        n, p, K, F = xb.shape[0], self.p, self.K, self.F
        E = len(self.src)
        x = ag.Tensor(xb.astype(self.dtype))
        Z = ag.concat([self.emb, ag.Tensor(self.onehot)], axis=1)
        q = (Z @ self.Q).reshape(1, p, K, F)
        kz = (Z @ self.Kz).reshape(1, p, K, F)
        xj = ag.gather1(x, self.ei_dst)  # (n, E)
        pre = ag.gather1(q, self.ei_src) + xj.reshape(n, E, 1, 1) * self.w + ag.gather1(kz, self.ei_dst)
        e = (ag.leaky_relu(pre, 0.2) * self.a).sum(-1)  # (n, E, K)
        m = ag.segment_max1_const(e.data, self.ei_src)
        ex = ag.exp(e - ag.Tensor(m[:, self.src]))
        alpha = ex / ag.gather1(ag.segment_sum1(ex, self.ei_src), self.ei_src)
        sj = ag.gather1(self.s.reshape(1, p, K), self.ei_dst)  # (1, E, K)
        msg = alpha * sj * xj.reshape(n, E, 1)
        xhat = ag.segment_sum1(msg, self.ei_src).sum(-1) * (1.0 / K) + self.b
        return xhat, alpha

    def _loss(self, xb):
        xhat, _ = self._forward(xb)
        return ((xhat - ag.Tensor(xb.astype(self.dtype))) ** 2).mean()

    def fit(self, X, val_frac=0.2):
        n = X.shape[0]
        perm = self.rng.permutation(n)
        nv = max(2, int(val_frac * n))
        va, tr = perm[:nv], perm[nv:]
        opt = ag.Adam(self.params, lr=self.lr, weight_decay=self.wd)
        best, state, wait = np.inf, None, 0
        self.history = []
        for ep in range(self.epochs):
            sh = self.rng.permutation(tr)
            for i in range(0, len(sh), self.bs):
                opt.zero_grad()
                loss = self._loss(X[sh[i:i + self.bs]])
                loss.backward()
                opt.step()
            vl = float(np.mean([self._loss(X[va[i:i + self.bs]]).data for i in range(0, len(va), self.bs)]))
            ag.free_memory()
            self.history.append(vl)
            if vl < best - 1e-5:
                best, wait, state = vl, 0, [p.data.copy() for p in self.params]
            else:
                wait += 1
                if wait >= self.patience:
                    break
        if state is not None:
            for p, d in zip(self.params, state):
                p.data = d
        return self

    def transform(self, X, batch=64):
        out = []
        for i in range(0, X.shape[0], batch):
            xh, _ = self._forward(X[i:i + batch])
            out.append(0.5 * (X[i:i + batch] + xh.data))
        return np.concatenate(out).astype(np.float64)

    def edge_effects(self, X, batch=64):
        """Mean attention and mean signed effect alpha_ij * s_j per directed edge."""
        A = np.zeros(len(self.src))
        for i in range(0, X.shape[0], batch):
            _, al = self._forward(X[i:i + batch])
            A += al.data.sum(0).mean(-1)
        A /= X.shape[0]
        S = self.s.data[self.dst].mean(-1)
        return A, A * S
