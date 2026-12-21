"""y = f(X) for a random teacher f(x) = sum_k v_k relu(w_k . x + b_k).

    dense   K = ceil(N/2), ~90% of the weights nonzero
    sparse  K = 5N,        ~10% of the weights nonzero

Usage:
    from inputs import make_X
    from teacher_relu import dense_teacher
    X = make_X("lhs", N=10, d=2, seed=0)
    y, teacher = dense_teacher(X, seed=0)
    teacher["W"], teacher["v"], teacher["nnz"]
"""
import math

import numpy as np


TEACHERS = {
    #          K(N)                         fraction of nonzero weights
    "dense":  dict(K=lambda N: math.ceil(N / 2), density=0.9),
    "sparse": dict(K=lambda N: 5 * N,            density=0.1),
}


# ── generators ───────────────────────────────────────────────────────────────

def dense_teacher(X, seed=0):
    """K = ceil(N/2) neurons, ~90% of the weights nonzero.  Returns y, teacher."""
    g = TEACHERS["dense"]
    return make_teacher_data(X, g["K"](len(X)), g["density"], seed, stream=0)


def sparse_teacher(X, seed=0):
    """K = 5N neurons, ~10% of the weights nonzero.  Returns y, teacher."""
    g = TEACHERS["sparse"]
    return make_teacher_data(X, g["K"](len(X)), g["density"], seed, stream=1)


def make_teacher_data(X, K, density, seed=0, stream=0):
    """y = teacher(X), K neurons, each weight nonzero with probability `density`.
    `stream` keeps generators with the same seed independent."""
    rng = np.random.default_rng([seed, stream])
    W, b, v = _random_teacher(X.shape[1], K, density, rng)
    y = np.maximum(X @ W + b, 0.0) @ v
    return y, _teacher(W, b, v)


def _random_teacher(d, K, density, rng):
    # every neuron keeps at least one nonzero input weight
    mask = rng.random((d, K)) < density
    for k in np.flatnonzero(~mask.any(axis=0)):
        mask[rng.integers(d), k] = True
    b_mask = rng.random(K) < density

    W = rng.normal(0.0, 0.5, size=(d, K)) * mask
    b = rng.normal(0.0, 0.1, size=K) * b_mask
    v = rng.normal(0.0, 0.5, size=K)
    return W, b, v


def _teacher(W, b, v):
    """Formulation form: W (d+1, K) = |v_k| [b_k; w_k] (row 0 = bias), v in {-1,+1}^K."""
    W_path = np.vstack([b, W]) * np.abs(v)
    v_sign = np.where(v < 0, -1.0, 1.0)
    used = np.any(W_path != 0, axis=0)
    return dict(W=W_path, v=v_sign, W_raw=W, b_raw=b, v_raw=v,
                nnz=int(np.count_nonzero(W_path)), neurons=int(used.sum()))


if __name__ == "__main__":
    from inputs import make_X
    X = make_X("lhs", N=10, d=2, seed=0)
    for gen in (dense_teacher, sparse_teacher):
        y, teacher = gen(X, seed=0)
        f = np.maximum(teacher["W"][0] + X @ teacher["W"][1:], 0.0) @ teacher["v"]
        print(f"{gen.__name__}: K={teacher['W'].shape[1]}  nnz={teacher['nnz']}  "
              f"max|f-y|={np.max(np.abs(f - y)):.1e}")
