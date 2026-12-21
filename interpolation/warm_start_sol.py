"""Warm start for a model from the benchmark network of an instance.

    sol = warm_start_sol(id, "MILP3")      # or warm_start_sol(id, MILP3)

The stored benchmark network is already normalized (v in {-1,+1}, |v_k| folded into W);
this builds the start values of every variable the model has.  Returns None if the
instance has no feasible benchmark network (the model then uses theoretical bounds).

    all models          W (d+1, K) row 0 = bias, p, q, z (N, K), t (d+1, K), obj = sum t
    MINLP1              + v (K,), u = W v
    MINLP2              + vprime = (v + 1) / 2
    MILP1               + vprime, r = p vprime
    MILP2-4, custom     + v, k_prime, L (K,);  neurons sorted: v = -1 first, L ascending
                          within each sign block (the order lex requires)

Whether the start is feasible is checked in Gurobi by the model (formulation._use_start).
"""
import numpy as np


def warm_start_sol(id, model):
    """Start values for `model` (a name like "MILP3" / "MILP3_k" or the function itself)."""
    from instances import get
    name = model if isinstance(model, str) else model.__name__
    base = name[:-2] if name.endswith("_k") else name
    inst = get(id)
    if inst.start is None:
        return None

    W, v = inst.start
    K = max(inst.K_bm, 1)
    W, v, k_prime = _ordered(W, v, K)
    X = inst.X
    h = W[0] + X @ W[1:]
    t = (W != 0).astype(int)
    sol = dict(W=W, p=np.maximum(h, 0.0), q=np.maximum(-h, 0.0), z=(h > 0).astype(int), t=t,
               obj=int(t.sum()))
    if base == "MINLP1":
        sol.update(v=v, u=W * v)
    elif base in ("MINLP2", "MILP1"):
        sol["vprime"] = (v > 0).astype(int)
        if base == "MILP1":
            sol["r"] = sol["p"] * sol["vprime"]
    else:
        sol.update(v=v, k_prime=k_prime, L=t[1:].T @ (2 ** np.arange(X.shape[1])))
    return sol


def _ordered(W, v, K):
    """Drop unused neurons, pad to K with zero neurons (v = +1) and sort: v = -1 first,
    L = sum_i 2^(i-1) [w_ik != 0] ascending within each sign block."""
    W = np.asarray(W, dtype=float)
    v = np.where(np.asarray(v, dtype=float) < 0, -1.0, 1.0)
    used = np.any(W != 0, axis=0)
    W, v = W[:, used], v[used]
    d = W.shape[0] - 1
    if W.shape[1] > K:
        raise ValueError(f"warm start has {W.shape[1]} neurons, the model only {K}")
    W = np.hstack([W, np.zeros((d + 1, K - W.shape[1]))])
    v = np.concatenate([v, np.ones(K - len(v))])
    L = (W[1:] != 0).T @ (2 ** np.arange(d))
    order = sorted(range(K), key=lambda k: (v[k] > 0, L[k], k))
    return W[:, order], v[order], int(np.sum(v < 0))
