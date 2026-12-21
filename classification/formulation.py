"""MIP formulations for the sparsest single-hidden-layer ReLU network
f(x) = sum_k v_k ReLU(w_k . x + b_k) with K hidden neurons that fits the labels exactly,
f(x^n) = y_n in {-1, +1}, minimizing the number of nonzero weights and biases sum_{i,k} t_ik.

    MINLP1  Fischetti & Jo: v continuous, sparsity on u = W * v (bilinear)       paper: MINLP
    MILP1   v = 2v' - 1 with v' binary, r = p * v' linearized (McCormick)          paper: MILP
    MILP6   enumeration over k' = #{k : v_k = -1}, k' = 1..K-1, one subproblem     paper: eMILP
            each, with lexicographic symmetry breaking, the activation trick, nonempty
            neurons and a CPU-time limit per subproblem (SUBPROBLEM_WEIGHTS)

The time limit is CPU time of the calling process: the caller sets CPU_DEADLINE (a
time.process_time() value) and a Gurobi callback stops the solve once it is reached.

Every solver returns (W, v, UB, status, nodes, runtime, LB) with W of shape (d+1, K)
(rows 0..d-1 weights, row d bias, already multiplied by |v_k|) and v in {-1, +1}^K, as numpy
arrays (None if no solution was found).
"""
import time

import numpy as np
import gurobipy as gp
from gurobipy import GRB

EPS = 1e-6

# CPU-time deadline of the whole solve (set by the caller) and of the current MILP6 subproblem.
CPU_DEADLINE = None
SUB_CPU_DEADLINE = None

# MILP6: relative time limits of the k' subproblems 1..K-1, in the order the loop solves them
# (closest to K/2 first, ties broken toward k' > K/2). Given for a total of 900 s; any total is
# split in the same proportions.
SUBPROBLEM_WEIGHTS = {5: [500, 200, 100, 100],
                      10: [300, 150, 150, 75, 75, 50, 50, 25, 25]}

# One record per k' subproblem of the last MILP6 call.
LAST_SUBPROBLEMS = []


# ── shared model pieces ──────────────────────────────────────────────────────

def _new_model(threads=None, nonconvex=False):
    m = gp.Model()
    if threads is not None:
        m.setParam('Threads', threads)
    m.setParam('NodefileStart', 4)   # write B&B tree to disk beyond 4 GB
    if nonconvex:
        m.setParam('NonConvex', 2)
    return m


def _big_M(X, w_Bound, b_Bound):
    return np.sum(w_Bound * np.abs(X), axis=1) + b_Bound


def _add_W(m, d, K, w_Bound, b_Bound):
    W = m.addVars(d + 1, K, lb=-w_Bound, ub=w_Bound, name="W")
    for k in range(K):
        W[d, k].lb, W[d, k].ub = -b_Bound, b_Bound
    return W


def _add_relu(m, W, p, q, z, X, d, K, N, M_n):
    """w_k . x^n + b_k = p_nk - q_nk,  p <= M z,  q <= M (1 - z)."""
    for n in range(N):
        for k in range(K):
            m.addConstr(gp.quicksum(W[i, k] * X[n, i] for i in range(d)) + W[d, k]
                        == p[n, k] - q[n, k])
            m.addConstr(p[n, k] <= M_n[n] * z[n, k])
            m.addConstr(q[n, k] <= M_n[n] * (1 - z[n, k]))


def _add_sparsity(m, W, t, d, K, w_Bound, b_Bound):
    """|W_ik| <= bound * t_ik."""
    for i in range(d + 1):
        B = b_Bound if i == d else w_Bound
        for k in range(K):
            m.addConstr(-B * t[i, k] <= W[i, k])
            m.addConstr(W[i, k] <= B * t[i, k])


def _add_hidden(m, X, K, w_Bound, b_Bound):
    """W, ReLU split p - q with indicators z, sparsity indicators t, objective sum t."""
    N, d = X.shape
    W = _add_W(m, d, K, w_Bound, b_Bound)
    p = m.addVars(N, K, lb=0.0, name="p")
    q = m.addVars(N, K, lb=0.0, name="q")
    z = m.addVars(N, K, vtype=GRB.BINARY, name="z")
    t = m.addVars(d + 1, K, vtype=GRB.BINARY, name="t")
    m.setObjective(t.sum(), GRB.MINIMIZE)
    M_n = _big_M(X, w_Bound, b_Bound)
    _add_relu(m, W, p, q, z, X, d, K, N, M_n)
    return W, p, t, z, M_n


def _add_lex(m, t, d, K, k_):
    """Lexicographic order of the sparsity patterns inside each sign block."""
    L = m.addVars(K, lb=0, ub=2 ** d - 1, name="L")
    for k in range(K):
        m.addConstr(L[k] == gp.quicksum(2 ** i * t[i, k] for i in range(d)))
    for k in range(k_ - 1):
        m.addConstr(L[k] <= L[k + 1])
    for k in range(k_, K - 1):
        m.addConstr(L[k] <= L[k + 1])


def _activation_trick(m, z, t, d, K, N):
    """z_nk <= sum_{i=0..d} t_ik: a neuron whose parameters are all zero outputs 0
    everywhere, so it is marked inactive (z = 0) on every point."""
    for k in range(K):
        t_sum = gp.quicksum(t[i, k] for i in range(d + 1))
        for n in range(N):
            m.addConstr(z[n, k] <= t_sum, name=f"act[{n},{k}]")


def _nonzero_neurons(m, t, d, K, k_, tried):
    """Nonempty-neuron constraints for subproblem k_ (neurons 0..k_-1 have v = -1, neurons
    k_..K-1 have v = +1; each block sorted by increasing L, so neurons without weights come
    first and the last neuron of a block has the largest L). Valid only when the sample has
    both labels (the caller checks). Empty neurons are pushed to the side tried first, using
    the set `tried` of subproblems solved earlier in the loop:
        k_ > K/2: the last +1 neuron is nonempty; if k_ - 1 was tried, every -1 neuron is
                  nonempty (a network with an empty -1 neuron is also in k_ - 1), otherwise the
                  last -1 neuron is.
        k_ < K/2: symmetric, with the roles of -1 and +1 swapped.
        k_ = K/2: the last -1 neuron and the last +1 neuron are nonempty.
    Exact for any loop order: of the subproblems k_ in [n-, n- + e] that can hold a network
    (n- nonempty -1 neurons, e empty ones), the first one tried has no 'all nonempty'
    constraint on a block holding an empty neuron."""
    last_neg = [k_ - 1] if k_ >= 1 else []
    last_pos = [K - 1] if k_ < K else []
    if 2 * k_ > K:
        neurons = (list(range(k_)) if k_ - 1 in tried else last_neg) + last_pos
    elif 2 * k_ < K:
        neurons = last_neg + (list(range(k_, K)) if k_ + 1 in tried else last_pos)
    else:
        neurons = last_neg + last_pos
    for k in sorted(set(neurons)):
        m.addConstr(gp.quicksum(t[i, k] for i in range(d + 1)) >= 1, name=f"nz[{k}]")


def _remaining():
    """CPU seconds left before CPU_DEADLINE."""
    return CPU_DEADLINE - time.process_time()


def _callback(model, where):
    limit = CPU_DEADLINE if SUB_CPU_DEADLINE is None else min(CPU_DEADLINE, SUB_CPU_DEADLINE)
    if time.process_time() >= limit:
        model.terminate()


def _optimize(m, cutoff=None):
    if CPU_DEADLINE is None:
        raise ValueError('set formulation.CPU_DEADLINE before solving')
    if cutoff is not None and np.isfinite(cutoff):
        m.setParam('Cutoff', cutoff)
    m.optimize(_callback)


def _finish(m, W_out, v_out):
    """Collect stats and free the model (W/v must already be numpy arrays)."""
    UB = float(m.ObjVal) if m.SolCount > 0 and np.isfinite(m.ObjVal) else float('inf')
    try:
        LB = float(m.ObjBound) if np.isfinite(m.ObjBound) else None
    except Exception:
        LB = None
    # INTERRUPTED only comes from the CPU-time callback, so it is a time limit too
    status = {GRB.OPTIMAL: "Optimal", GRB.TIME_LIMIT: "TimeLimit", GRB.INTERRUPTED: "TimeLimit",
              GRB.INFEASIBLE: "Infeasible", GRB.INF_OR_UNBD: "Infeasible",
              GRB.CUTOFF: "Cutoff"}.get(m.status, "Unknown")
    nodes, runtime = int(m.NodeCount), float(m.Runtime)
    m.dispose()
    return W_out, v_out, UB, status, nodes, runtime, LB


def _extract_W(W, d, K):
    return np.array([[W[i, k].X for k in range(K)] for i in range(d + 1)])


# ── formulations ─────────────────────────────────────────────────────────────

def MINLP1(X, y, K, w_Bound, b_Bound, v_Bound, threads=None):
    """Fischetti & Jo: v continuous, sparsity on u = W * v."""
    N, d = X.shape
    y = np.asarray(y, dtype=float).ravel()
    m = _new_model(threads, nonconvex=True)

    W = _add_W(m, d, K, w_Bound, b_Bound)
    v = m.addVars(K, lb=-v_Bound, ub=v_Bound, name="v")
    p = m.addVars(N, K, lb=0.0, name="p")
    q = m.addVars(N, K, lb=0.0, name="q")
    z = m.addVars(N, K, vtype=GRB.BINARY, name="z")
    u = m.addVars(d + 1, K, lb=-w_Bound * v_Bound, ub=w_Bound * v_Bound, name="u")
    for k in range(K):
        u[d, k].lb, u[d, k].ub = -b_Bound * v_Bound, b_Bound * v_Bound
    t = m.addVars(d + 1, K, vtype=GRB.BINARY, name="t")

    m.setObjective(t.sum(), GRB.MINIMIZE)
    _add_relu(m, W, p, q, z, X, d, K, N, _big_M(X, w_Bound, b_Bound))
    for n in range(N):
        m.addQConstr(gp.quicksum(p[n, k] * v[k] for k in range(K)) == float(y[n]))
    for i in range(d + 1):
        for k in range(K):
            m.addQConstr(u[i, k] == W[i, k] * v[k])
    _add_sparsity(m, u, t, d, K, w_Bound * v_Bound, b_Bound * v_Bound)

    _optimize(m)
    W_out = v_out = None
    if m.SolCount > 0:
        # ReLU is positively homogeneous: fold |v_k| into column k so that W holds the path
        # products v_k [w_k, b_k] up to sign and v is in {-1,+1}^K
        v_val = np.array([v[k].X for k in range(K)])
        W_out = _extract_W(W, d, K) * np.abs(v_val)
        W_out[np.abs(W_out) <= EPS] = 0.0
        v_out = np.where(v_val < 0, -1.0, 1.0)
    return _finish(m, W_out, v_out)


def MILP1(X, y, K, w_Bound, b_Bound, threads=None):
    """v = 2v' - 1 with v' binary; r = p * v' linearized (McCormick)."""
    N, d = X.shape
    y = np.asarray(y, dtype=float).ravel()
    m = _new_model(threads)
    W, p, t, _, M_n = _add_hidden(m, X, K, w_Bound, b_Bound)
    v_ = m.addVars(K, vtype=GRB.BINARY, name="v'")
    r = m.addVars(N, K, lb=0.0, name="r")
    for n in range(N):
        m.addConstr(gp.quicksum(2 * r[n, k] - p[n, k] for k in range(K)) == float(y[n]))
        for k in range(K):
            m.addConstr(r[n, k] <= M_n[n] * v_[k])
            m.addConstr(p[n, k] - M_n[n] * (1 - v_[k]) <= r[n, k])
            m.addConstr(r[n, k] <= p[n, k])
    _add_sparsity(m, W, t, d, K, w_Bound, b_Bound)

    _optimize(m)
    W_out = v_out = None
    if m.SolCount > 0:
        W_out = _extract_W(W, d, K)
        v_out = np.array([2 * round(v_[k].X) - 1 for k in range(K)], dtype=float)
    return _finish(m, W_out, v_out)


def _solve_k(X, y, K, k_, *, w_Bound, b_Bound, threads, cutoff, tried):
    """One MILP6 subproblem: v fixed to (-1,...,-1, +1,...,+1) with k_ minus signs."""
    N, d = X.shape
    v = np.array([-1.0] * k_ + [1.0] * (K - k_))
    m = _new_model(threads)
    W, p, t, z, _ = _add_hidden(m, X, K, w_Bound, b_Bound)
    for n in range(N):
        m.addConstr(gp.quicksum(v[k] * p[n, k] for k in range(K)) == float(y[n]))
    _add_sparsity(m, W, t, d, K, w_Bound, b_Bound)
    _add_lex(m, t, d, K, k_)
    _activation_trick(m, z, t, d, K, N)
    if (y > 0).any() and (y < 0).any():    # both labels only
        _nonzero_neurons(m, t, d, K, k_, set(tried))
    _optimize(m, cutoff)
    W_out = _extract_W(W, d, K) if m.SolCount > 0 else None
    return _finish(m, W_out, v)


def MILP6(X, y, K, w_Bound, b_Bound, threads=None):
    """Solve one subproblem per k' = 1..K-1 (closest to K/2 first), each with a cutoff at the
    best objective so far, and return the best. (k' = 0 and K are infeasible when both labels
    occur; with one label the optimum, a single constant neuron, is also found in some
    1 <= k' <= K-1.)

    Subproblem i gets its own CPU-time limit, remaining budget x w_i / (sum of w_j over the
    subproblems not solved yet), with the weights SUBPROBLEM_WEIGHTS[K] in the order solved.
    Time left over by a subproblem that ends early is thus shared among the remaining ones in
    proportion to their weights. A subproblem stopped at its own limit does not end the loop,
    and since every subproblem is then tried, the returned lower bound (the minimum over the
    subproblems) is valid.

    Each subproblem is recorded in LAST_SUBPROBLEMS (k', status, CPU and Gurobi time, time
    limit, nodes, UB, LB, cutoff)."""
    global SUB_CPU_DEADLINE
    y = np.asarray(y, dtype=float).ravel()
    mid = K // 2
    k_order = sorted(range(1, K), key=lambda k_: (abs(k_ - mid), k_ < mid))
    weights = SUBPROBLEM_WEIGHTS.get(K)
    if weights is None or len(weights) != len(k_order):
        print(f'MILP6: no subproblem weights for K = {K}; using equal weights')
        weights = [1.0] * len(k_order)

    best = (float('inf'), None, None)
    global_lb, total_nodes, total_time = None, 0, 0.0
    any_timelimit = skipped = False
    tried = []                  # subproblems solved to completion so far
    LAST_SUBPROBLEMS.clear()

    for pos, k_ in enumerate(k_order):
        rem = _remaining()
        if rem < 0.5:
            skipped = True
            break
        # the objective is an integer, so this cutoff keeps only strictly better solutions
        cutoff = round(best[0]) - 0.999 if best[0] < float('inf') else None
        limit = rem * weights[pos] / sum(weights[pos:])
        SUB_CPU_DEADLINE = time.process_time() + limit
        cpu0 = time.process_time()
        try:
            W, v, UB, status, nodes, runtime, LB = _solve_k(
                X, y, K, k_, w_Bound=w_Bound, b_Bound=b_Bound, threads=threads,
                cutoff=cutoff, tried=tried)
        finally:
            SUB_CPU_DEADLINE = None
        LAST_SUBPROBLEMS.append(dict(
            k=k_, status=status, cpu_seconds=time.process_time() - cpu0, gurobi_seconds=runtime,
            time_limit=limit, nodes=nodes, UB=UB if np.isfinite(UB) else None, LB=LB,
            cutoff=cutoff))
        total_nodes += nodes
        total_time += runtime
        any_timelimit |= status == "TimeLimit"
        if status != "TimeLimit":
            tried.append(k_)
        if status == "TimeLimit" and LB is not None:
            global_lb = LB if global_lb is None else min(global_lb, LB)
        if W is not None and UB < best[0]:
            best = (UB, W, v)

    UB, W, v = best
    if W is not None and not any_timelimit and not skipped:
        status = "Optimal"      # every subproblem finished, so the enumeration is exact
        global_lb = UB
    elif any_timelimit or skipped:
        status = "TimeLimit"
        if global_lb is not None and W is not None:
            global_lb = min(global_lb, UB)
    elif W is None:
        status = "NoSolution"
    else:
        status = "Unknown"
    return W, v, UB, status, total_nodes, total_time, global_lb


FORMULATIONS = {'MINLP1': MINLP1, 'MILP1': MILP1, 'MILP6': MILP6}


# ── solution statistics ──────────────────────────────────────────────────────

def decision(W, v, X):
    """f(x) = sum_k v_k relu(w_k . x + b_k).  W: (d+1, K), v: (K,)."""
    return np.maximum(X @ W[:-1] + W[-1], 0.0) @ np.asarray(v, dtype=float)


def count_weights(W, eps=EPS):
    return int(np.sum(np.abs(W) > eps))


def count_neurons(W, eps=EPS):
    return int(np.sum(np.any(np.abs(W) > eps, axis=0)))
