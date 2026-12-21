"""Input data X (N, d) in [-1, 1]^d, reproducible from (method, N, d, seed).

    lhs       Latin hypercube, discrepancy optimized (default): spread out, no near-duplicates
    sobol     scrambled Sobol sequence (balanced when N is a power of 2)
    uniform   i.i.d. Unif[-1, 1]^d
    sphere    uniform on the unit sphere

Close points with different y force large weights, which inflates bounds and big-M;
lhs and sobol avoid them.  min_distance(X) checks it.

Usage:
    from inputs import make_X
    X = make_X("lhs", N=10, d=2, seed=0)
"""
import warnings

import numpy as np
from scipy.stats import qmc

METHODS = ("lhs", "sobol", "uniform", "sphere")


def make_X(method, N, d, seed=0):
    """X (N, d) drawn by `method` (one of METHODS) with random seed `seed`."""
    rng = np.random.default_rng(seed)
    if method == "lhs":
        opt = "random-cd" if d >= 2 else None
        U = qmc.LatinHypercube(d, optimization=opt, rng=rng).random(N)
    elif method == "sobol":
        with warnings.catch_warnings():             # warns when N is not 2^m
            warnings.simplefilter("ignore", UserWarning)
            U = qmc.Sobol(d, scramble=True, rng=rng).random(N)
    elif method == "uniform":
        U = rng.random((N, d))
    elif method == "sphere":
        G = rng.normal(size=(N, d))
        return G / np.linalg.norm(G, axis=1, keepdims=True)
    else:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    return 2.0 * U - 1.0                            # [0, 1]^d -> [-1, 1]^d


def min_distance(X):
    """Smallest distance between two points of X (inf for one point)."""
    if len(X) < 2:
        return float("inf")
    D = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
    return float(D[np.triu_indices(len(X), 1)].min())


if __name__ == "__main__":
    for method in METHODS:
        X = make_X(method, N=20, d=2, seed=0)
        same = np.array_equal(X, make_X(method, N=20, d=2, seed=0))
        print(f"{method:8s} range=[{X.min():+.2f}, {X.max():+.2f}]  "
              f"min distance={min_distance(X):.3f}  reproducible={same}")
