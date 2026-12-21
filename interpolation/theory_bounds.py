"""Theoretical weight bounds that guarantee an exact interpolant (weight-bounds.tex).

For data with  x^n in [-R, R]^d,  |y^n| <= L,  ||x^n - x^m||_inf >= Delta  (n != m),
there is a network with K = N neurons and f(x^n) = y^n for all n satisfying

    v_k in {-1, +1},   |w_ik| <= B,   |b_k| <= max(L, d R B),   B = 4 L N (N - 1) / Delta.

These bounds guarantee feasibility, not that a sparsest interpolant lies inside them.
Consistent duplicate points are merged first; duplicates with different y cannot be
interpolated.

    theoretical_bounds(X, y)    dict of bounds
    construct(X, y)             the network from the proof (checks the bounds)
    add_to_index(ids=None)      store the bounds in instances.json / instances.csv
"""
import numpy as np


def theoretical_bounds(X, y):
    """Bounds for (X, y).  Returns dict(R, L, Delta, N, w_Bound, b_Bound, v_Bound, K, M_max)
    with W row 0 = bias as in the formulations (w_Bound for inputs, b_Bound for bias)."""
    X, y = _merge_duplicates(X, y)
    N, d = X.shape
    R = float(np.max(np.abs(X)))
    L = float(np.max(np.abs(y)))
    if N == 1:                                       # one constant neuron
        Delta, B, b = None, 0.0, L
    else:
        Delta = _min_distance_inf(X)
        B = 4.0 * L * N * (N - 1) / Delta
        b = max(L, d * R * B)
    M = np.sum(B * np.abs(X), axis=1) + b            # big-M of formulation._big_M
    return dict(R=R, L=L, Delta=Delta, N=N, w_Bound=B, b_Bound=b, v_Bound=1.0, K=N,
                M_max=float(M.max()))


def construct(X, y, seed=0, tries=1000):
    """The interpolant from the proof: W (d+1, N) with row 0 = bias, v in {-1,+1}^N.
    Returns dict(W, v, a, max_residual, within_bounds)."""
    X, y = _merge_duplicates(X, y)
    N, d = X.shape
    bd = theoretical_bounds(X, y)
    W = np.zeros((d + 1, N))
    v = np.ones(N)
    W[0, 0], v[0] = abs(y[0]), _sign(y[0])
    a = np.zeros(d)
    if N >= 2:
        # a direction with every projected gap >= Delta / (N (N-1)); each draw works w.p. >= 1/2
        rng = np.random.default_rng(seed)
        for _ in range(tries):
            a = rng.uniform(-1, 1, d)
            t = X @ a
            if np.min(np.diff(np.sort(t))) >= bd["Delta"] / (N * (N - 1)):
                break
        else:
            raise RuntimeError("no separating direction found")
        order = np.argsort(t)
        t, ys = t[order], y[order]
        s = np.diff(ys) / np.diff(t)
        c = np.concatenate([[s[0]], np.diff(s)])
        W[0, 0], v[0] = abs(ys[0]), _sign(ys[0])
        for j in range(N - 1):
            W[1:, j + 1] = abs(c[j]) * a
            W[0, j + 1] = -abs(c[j]) * t[j]
            v[j + 1] = _sign(c[j])
    f = np.maximum(W[0] + X @ W[1:], 0.0) @ v
    tol = 1e-9 * max(1.0, bd["b_Bound"])
    within = bool(np.all(np.abs(W[1:]) <= bd["w_Bound"] + tol)
                  and np.all(np.abs(W[0]) <= bd["b_Bound"] + tol))
    return dict(W=W, v=v, a=a, max_residual=float(np.max(np.abs(f - y))),
                within_bounds=within)


def add_to_index(ids=None, verbose=True):
    """Compute the bounds for stored instances (default: all) and save them as
    Instance.theory, which adds the th_* columns to instances.csv."""
    import instances
    store = instances._read()
    for id in (list(store) if ids is None else ids):
        inst = store[id]
        th = theoretical_bounds(inst.X, inst.y)
        con = construct(inst.X, inst.y)
        th.update(construction_residual=con["max_residual"],
                  construction_within_bounds=con["within_bounds"])
        inst.theory = th
        if verbose:
            print(f"id {id}: w_Bound={th['w_Bound']:.3g}  b_Bound={th['b_Bound']:.3g}  "
                  f"M_max={th['M_max']:.3g}  (construction residual "
                  f"{con['max_residual']:.1e}, within bounds={con['within_bounds']})")
    instances._write(store)


def _merge_duplicates(X, y):
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float).ravel()
    Xu, idx, inv = np.unique(X, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    yu = y[idx]
    if not np.allclose(y, yu[inv]):
        raise ValueError("identical inputs with different labels cannot be interpolated")
    return Xu, yu


def _min_distance_inf(X):
    D = np.max(np.abs(X[:, None, :] - X[None, :, :]), axis=-1)
    return float(D[np.triu_indices(len(X), 1)].min())


def _sign(c):
    return 1.0 if c >= 0 else -1.0


if __name__ == "__main__":
    add_to_index()
