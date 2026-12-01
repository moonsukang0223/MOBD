"""A minimal reverse-mode automatic differentiation engine in NumPy.

It supports exactly the operations needed by the GAT, MOVE and GCN modules of
MOBD (broadcasting arithmetic, matmul, elementwise nonlinearities, reductions,
gather / segment-sum over graph edges).  Keeping it dependency-free makes the
whole framework runnable with only numpy/scipy/scikit-learn.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def _unbroadcast(grad, shape):
    """Sum `grad` so that it has `shape` (reverse of numpy broadcasting)."""
    if grad.shape == shape:
        return grad
    ndim_extra = grad.ndim - len(shape)
    if ndim_extra > 0:
        grad = grad.sum(axis=tuple(range(ndim_extra)))
    axes = tuple(i for i, s in enumerate(shape) if s == 1 and grad.shape[i] != 1)
    if axes:
        grad = grad.sum(axis=axes, keepdims=True)
    return grad.reshape(shape)


import gc


def free_memory():
    """Collect reference cycles created by forward-only passes."""
    gc.collect()


class Tensor:
    __slots__ = ("data", "grad", "_parents", "_backward", "requires_grad")

    def __init__(self, data, parents=(), backward=None, requires_grad=False):
        self.data = np.asarray(data)
        self.grad = None
        self._parents = parents
        self._backward = backward
        self.requires_grad = requires_grad or any(p.requires_grad for p in parents)

    # ------------------------------------------------------------------ utils
    @property
    def shape(self):
        return self.data.shape

    def _acc(self, g):
        if not self.requires_grad:
            return
        self.grad = g if self.grad is None else self.grad + g

    def backward(self, grad=None):
        topo, seen = [], set()

        def build(t):
            if id(t) in seen:
                return
            seen.add(id(t))
            for p in t._parents:
                build(p)
            topo.append(t)

        build(self)
        self.grad = np.ones_like(self.data) if grad is None else grad
        for t in reversed(topo):
            if t._backward is not None and t.grad is not None:
                t._backward(t.grad)
            # free the graph (breaks closure reference cycles -> no memory build-up)
            if t._parents:
                t._backward, t._parents, t.grad = None, (), None

    # ------------------------------------------------------------ arithmetic
    def __add__(self, other):
        other = as_tensor(other)
        out = Tensor(self.data + other.data, (self, other))

        def bw(g):
            self._acc(_unbroadcast(g, self.shape))
            other._acc(_unbroadcast(g, other.shape))

        out._backward = bw
        return out

    __radd__ = __add__

    def __neg__(self):
        out = Tensor(-self.data, (self,))
        out._backward = lambda g: self._acc(-g)
        return out

    def __sub__(self, other):
        return self + (-as_tensor(other))

    def __rsub__(self, other):
        return as_tensor(other) + (-self)

    def __mul__(self, other):
        other = as_tensor(other)
        out = Tensor(self.data * other.data, (self, other))

        def bw(g):
            self._acc(_unbroadcast(g * other.data, self.shape))
            other._acc(_unbroadcast(g * self.data, other.shape))

        out._backward = bw
        return out

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = as_tensor(other)
        out = Tensor(self.data / other.data, (self, other))

        def bw(g):
            self._acc(_unbroadcast(g / other.data, self.shape))
            other._acc(_unbroadcast(-g * self.data / other.data ** 2, other.shape))

        out._backward = bw
        return out

    def __rtruediv__(self, other):
        return as_tensor(other) / self

    def __pow__(self, k):
        out = Tensor(self.data ** k, (self,))
        out._backward = lambda g: self._acc(g * k * self.data ** (k - 1))
        return out

    def __matmul__(self, other):
        other = as_tensor(other)
        out = Tensor(self.data @ other.data, (self, other))

        def bw(g):
            if self.requires_grad:
                ga = g @ np.swapaxes(other.data, -1, -2) if other.data.ndim > 1 else np.multiply.outer(g, other.data)
                self._acc(_unbroadcast(ga, self.shape))
            if other.requires_grad:
                if self.data.ndim == 1:
                    gb = np.multiply.outer(self.data, g)
                else:
                    gb = np.swapaxes(self.data, -1, -2) @ (g if other.data.ndim > 1 else g[..., None])
                    if other.data.ndim == 1:
                        gb = gb[..., 0]
                other._acc(_unbroadcast(gb, other.shape))

        out._backward = bw
        return out

    # ------------------------------------------------------------ reductions
    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,))

        def bw(g):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self._acc(np.broadcast_to(g, self.shape).copy())

        out._backward = bw
        return out

    def mean(self, axis=None, keepdims=False):
        n = self.data.size if axis is None else np.prod([self.shape[a] for a in np.atleast_1d(axis)])
        return self.sum(axis, keepdims) * (1.0 / n)

    def reshape(self, *shape):
        out = Tensor(self.data.reshape(*shape), (self,))
        out._backward = lambda g: self._acc(g.reshape(self.shape))
        return out

    def __getitem__(self, idx):
        out = Tensor(self.data[idx], (self,))

        def bw(g):
            full = np.zeros_like(self.data)
            np.add.at(full, idx, g)
            self._acc(full)

        out._backward = bw
        return out


def as_tensor(x):
    return x if isinstance(x, Tensor) else Tensor(np.asarray(x, dtype=np.float64) if np.isscalar(x) else x)


def param(x):
    return Tensor(np.asarray(x), requires_grad=True)


# ------------------------------------------------------------ elementwise ops
def _unary(x, f, df):
    out = Tensor(f(x.data), (x,))
    out._backward = lambda g: x._acc(g * df(x.data, out.data))
    return out


def exp(x):
    return _unary(x, np.exp, lambda a, o: o)


def log(x):
    return _unary(x, np.log, lambda a, o: 1.0 / a)


def tanh(x):
    return _unary(x, np.tanh, lambda a, o: 1.0 - o ** 2)


def sigmoid(x):
    return _unary(x, lambda a: 1.0 / (1.0 + np.exp(-a)), lambda a, o: o * (1.0 - o))


def relu(x):
    return _unary(x, lambda a: np.maximum(a, 0), lambda a, o: (a > 0).astype(a.dtype))


def leaky_relu(x, slope=0.2):
    return _unary(x, lambda a: np.where(a > 0, a, slope * a), lambda a, o: np.where(a > 0, 1.0, slope).astype(a.dtype))


def elu(x):
    return _unary(x, lambda a: np.where(a > 0, a, np.expm1(np.minimum(a, 0))),
                  lambda a, o: np.where(a > 0, 1.0, o + 1.0).astype(a.dtype))


def softplus(x):
    return _unary(x, lambda a: np.logaddexp(0, a), lambda a, o: 1.0 / (1.0 + np.exp(-a)))


def concat(ts, axis=-1):
    out = Tensor(np.concatenate([t.data for t in ts], axis=axis), tuple(ts))
    sizes = np.cumsum([t.shape[axis] for t in ts])[:-1]

    def bw(g):
        for t, gi in zip(ts, np.split(g, sizes, axis=axis)):
            t._acc(gi)

    out._backward = bw
    return out


def bce_with_logits(logits, y):
    """Mean binary cross-entropy; y is a numpy array of 0/1."""
    y = np.asarray(y, dtype=logits.data.dtype)
    return (softplus(logits) - logits * y).mean()


# ------------------------------------------------------------ graph ops
class EdgeIndex:
    """Pre-computed sparse operators for gather/scatter over an edge list."""

    def __init__(self, idx, num_nodes):
        self.idx = np.asarray(idx)
        self.num_nodes = num_nodes
        E = len(self.idx)
        # S[i, e] = 1 if idx[e] == i   (num_nodes x E)
        self.S = sp.csr_matrix((np.ones(E), (self.idx, np.arange(E))), shape=(num_nodes, E))
        self.ST = self.S.T.tocsr()


def _apply_axis1(M, X):
    """Left-multiply sparse M along axis 1 of X (shape (n, a, ...)) -> (n, M.shape[0], ...)."""
    n, a = X.shape[0], X.shape[1]
    rest = X.shape[2:]
    Xt = np.moveaxis(X, 1, 0).reshape(a, -1)
    Y = M @ Xt
    return np.moveaxis(np.asarray(Y).reshape((M.shape[0], n) + rest), 0, 1)


def gather1(x, ei: EdgeIndex):
    """x[:, idx]  (gather along axis 1)."""
    out = Tensor(x.data[:, ei.idx], (x,))
    out._backward = lambda g: x._acc(_apply_axis1(ei.S, g).astype(x.data.dtype))
    return out


def segment_sum1(x, ei: EdgeIndex):
    """Sum entries of axis 1 that share the same idx -> axis length num_nodes."""
    out = Tensor(_apply_axis1(ei.S, x.data).astype(x.data.dtype), (x,))
    out._backward = lambda g: x._acc(g[:, ei.idx])
    return out


def segment_max1_const(x_data, ei: EdgeIndex):
    """Non-differentiable segment max along axis 1 (used for softmax stabilisation)."""
    shape = (x_data.shape[0], ei.num_nodes) + x_data.shape[2:]
    m = np.full(shape, -np.inf, dtype=x_data.dtype)
    xm = np.moveaxis(x_data, 1, 0)
    mm = np.moveaxis(m, 1, 0)
    np.maximum.at(mm, ei.idx, xm)
    return np.moveaxis(mm, 0, 1)


# ------------------------------------------------------------ optimiser
class Adam:
    def __init__(self, params, lr=1e-3, weight_decay=0.0, betas=(0.9, 0.999), eps=1e-8):
        self.params = list(params)
        self.lr, self.wd, self.b1, self.b2, self.eps = lr, weight_decay, betas[0], betas[1], eps
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad + self.wd * p.data
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            p.data = p.data - self.lr * mh / (np.sqrt(vh) + self.eps)
