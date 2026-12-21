"""MIP formulations for the sparsest single-hidden-layer ReLU network
f(x) = sum_k v_k ReLU(w_k . x + b_k), with K hidden neurons given explicitly
(intended usage: K = best_active_neurons from benchmark.compute_benchmark_sparsity).

Objective (both tasks): minimize the number of nonzero weights/biases  sum_{i,k} t_ik.

Two tasks share every formulation; pick one with `classification`:

    classification=False (default)   regression, exact interpolation
                                     f(x^n) = y_n
    classification=True              binary classification, hard margin (as in an SVM)
                                     s_n f(x^n) >= margin,   s_n = 2 y_n - 1 for y in {0, 1}
                                     (labels already in {-1, +1} are used as they are)

Formulations (ported from old/classification/chtc/formulation_new.py for regression and
old/classification/classification/formulation.py for classification):

    MINLP1  Fischetti & Jo           v continuous, u = W * v bilinear
    MINLP2  normalized output weight v = 2v' - 1, v' binary, bilinear p * v'
    MILP1   McCormick                r = p * v' linearized
    MILP2   output-weight enumeration over k' = #{k : v_k = -1}
    MILP3   MILP2 + lexicographic symmetry breaking
    MILP4   MILP3 + activation trick: z_nk <= sum_i t_ik (a neuron with no nonzero
            parameter is inactive on every point)
    MILP5a  MILP4 + nonempty neurons: every v = -1 neuron and the last v = +1 neuron have
            a nonzero parameter (weights or bias), when the sample has both labels
    MILP5b  MILP4 + nonempty neurons placed by the order of the subproblems: empty neurons
            go to the side tried first (see _nonzero_neurons), when the sample has both labels
    MILP6   MILP5b + a time limit per subproblem (SUBPROBLEM_WEIGHTS), k' = 1..K-1 only
    MILP2_k / MILP3_k                a single k' subproblem (for parallel jobs)

Every solver returns (W, v, UB, status, nodes, runtime, LB) with W of shape
(d+1, K) (rows 0..d-1 weights, row d bias), as numpy arrays (or None if no solution).

With indicators=True the variable bounds still apply, but binary implications
use native indicators so large or infinite bounds never enter the matrix.
objective_bound is an optional upper bound on the optimal path count.

Usage:
    from formulation import MILP3
    W, v, obj, status, nodes, runtime, LB = MILP3(X, y, K=3, w_Bound=2.0, b_Bound=2.0,
                                                 timeout_seconds=60)
    W, v, obj, *_ = MILP3(X, y01, K=3, w_Bound=2.0, b_Bound=2.0, timeout_seconds=60,
                          classification=True)
"""
import os
import time

import numpy as np
import gurobipy as gp
from gurobipy import GRB

EPS = 1e-6

# Optional deadline on the process's CPU time (a time.process_time() value), set by the
# caller. When set, a Gurobi callback stops the solve once it is reached, and the
# subproblem loop of MILP2/MILP3 counts it as running out of time. Gurobi's own
# TimeLimit (wall time, from `deadline` / `timeout_seconds`) still applies as a cap.
CPU_DEADLINE = None
# Deadline of the current k' subproblem (a time.process_time() value), set by the time-limit
# policy of MILP6 around each subproblem and reset to None after it; the callback stops the solve
# at whichever of CPU_DEADLINE and SUB_CPU_DEADLINE comes first.
SUB_CPU_DEADLINE = None

# MILP6: relative time limits of the k' subproblems 1..K-1, in the order the loop solves them
# (closest to K/2 first). Given for a total of 900 s; any total is split in the same proportions.
# K without an entry: equal weights.
SUBPROBLEM_WEIGHTS = {5: [500, 200, 100, 100],
                      10: [300, 150, 150, 75, 75, 50, 50, 25, 25]}

# One record per k' subproblem of the last _symmetry_loop call (all loop formulations).
LAST_SUBPROBLEMS = []


# ── labels ───────────────────────────────────────────────────────────────────

def to_sign(y):
    """Class labels -> signs in {-1, +1}: {0, 1} maps to 2y - 1, {-1, +1} is kept."""
    y = np.asarray(y, dtype=float).ravel()
    vals = set(np.unique(y).tolist())
    if vals <= {0.0, 1.0}:
        return 2.0 * y - 1.0
    if vals <= {-1.0, 1.0}:
        return y
    raise ValueError(f"classification labels must be in {{0,1}} or {{-1,+1}}, got {sorted(vals)}")


def _targets(y, classification):
    return to_sign(y) if classification else np.asarray(y, dtype=float).ravel()


# ── shared model pieces ──────────────────────────────────────────────────────

def _big_M(X, w_Bound, b_Bound):
    return np.sum(w_Bound * np.abs(X), axis=1) + b_Bound


def _new_model(threads=None, nonconvex=False):
    m = gp.Model()
    if threads is not None:
        m.setParam('Threads', threads)
    m.setParam('NodefileStart', 4)   # write B&B tree to disk beyond 4 GB
    if nonconvex:
        m.setParam('NonConvex', 2)
    return m


def _initial_bound(bound, indicators):
    # Large bounds can spoil the relaxation even with native indicators.
    # Enforce them at integer candidates instead (see _callback).
    return GRB.INFINITY if indicators and bound > 1e4 else bound


def _add_W(m, d, K, w_Bound, b_Bound, indicators):
    w = _initial_bound(w_Bound, indicators)
    b = _initial_bound(b_Bound, indicators)
    W = m.addVars(d + 1, K, lb=-w, ub=w, name="W")
    for k in range(K):
        W[d, k].lb, W[d, k].ub = -b, b
    if w != w_Bound or b != b_Bound:
        m.Params.LazyConstraints = 1
        m._lazy_bounds = []
        if w != w_Bound:
            m._lazy_bounds.extend((W[i, k], w_Bound) for i in range(d) for k in range(K))
        if b != b_Bound:
            m._lazy_bounds.extend((W[d, k], b_Bound) for k in range(K))
    return W


def _add_relu(m, W, p, q, z, X, d, K, N, M_n):
    """w_k . x^n + b_k = p_nk - q_nk,  p <= M z,  q <= M (1 - z)."""
    for n in range(N):
        for k in range(K):
            m.addConstr(gp.quicksum(W[i, k] * X[n, i] for i in range(d)) + W[d, k]
                        == p[n, k] - q[n, k])
            if M_n is None:
                m.addGenConstrIndicator(z[n, k], 0, p[n, k] == 0)
                m.addGenConstrIndicator(z[n, k], 1, q[n, k] == 0)
            else:
                m.addConstr(p[n, k] <= M_n[n] * z[n, k])
                m.addConstr(q[n, k] <= M_n[n] * (1 - z[n, k]))


def _add_sparsity(m, W, t, d, K, w_Bound, b_Bound, indicators):
    """|W_ik| <= bound * t_ik."""
    for i in range(d + 1):
        B = b_Bound if i == d else w_Bound
        for k in range(K):
            if indicators:
                m.addGenConstrIndicator(t[i, k], 0, W[i, k] == 0)
            else:
                m.addConstr(-B * t[i, k] <= W[i, k])
                m.addConstr(W[i, k] <= B * t[i, k])


def _add_objective(m, t, objective_bound):
    count = t.sum()
    m.setObjective(count, GRB.MINIMIZE)
    if objective_bound is not None:
        m.addConstr(count <= objective_bound, name='path_count_bound')


def _add_hidden(m, X, K, w_Bound, b_Bound, indicators, objective_bound):
    """W, ReLU split p - q with indicators z, sparsity indicators t, objective sum t."""
    N, d = X.shape
    W = _add_W(m, d, K, w_Bound, b_Bound, indicators)
    p = m.addVars(N, K, lb=0.0, name="p")
    q = m.addVars(N, K, lb=0.0, name="q")
    z = m.addVars(N, K, vtype=GRB.BINARY, name="z")
    t = m.addVars(d + 1, K, vtype=GRB.BINARY, name="t")
    _add_objective(m, t, objective_bound)
    M_n = None if indicators else _big_M(X, w_Bound, b_Bound)
    _add_relu(m, W, p, q, z, X, d, K, N, M_n)
    return W, p, t, z, M_n


def _add_output(m, expr, target, classification, margin, quadratic=False):
    """Regression: expr == y_n.   Classification: s_n * expr >= margin."""
    target = float(target)   # numpy scalar * gurobi expr would try to broadcast
    add = m.addQConstr if quadratic else m.addConstr
    if classification:
        add(target * expr >= margin)
    else:
        add(expr == target)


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
    """z_nk <= sum_{i=0..d} t_ik (weights and bias): a neuron whose parameters are all
    zero outputs 0 everywhere, so it is marked inactive (z = 0) on every point."""
    for k in range(K):
        t_sum = gp.quicksum(t[i, k] for i in range(d + 1))
        for n in range(N):
            m.addConstr(z[n, k] <= t_sum, name=f"act[{n},{k}]")


def _nonempty(m, t, d, k):
    """Neuron k has a nonzero parameter: sum_{i<=d} t_ik >= 1 (weights and bias)."""
    m.addConstr(gp.quicksum(t[i, k] for i in range(d + 1)) >= 1, name=f"nz[{k}]")


def _nonzero_neurons(m, t, d, K, k_, variant, tried):
    """Nonempty-neuron constraints of MILP5a / MILP5b for subproblem k_ (neurons 0..k_-1 have
    v = -1, neurons k_..K-1 have v = +1; each block sorted by increasing L, so neurons without
    weights come first and the last neuron of a block has the largest L). Valid only when the
    sample has both labels (the caller checks).

    variant 'a' (MILP5a): every v = -1 neuron and the last v = +1 neuron are nonempty.
        An empty v = -1 neuron contributes nothing, so the same network is found in subproblem
        k_ - 1; some v = +1 neuron must be nonempty to reach a positive target, and neurons
        without weights tie in the lexicographic order, so a nonempty one can be the last.
    variant 'b' (MILP5b): empty neurons are pushed to the side tried first, using the set
        `tried` of subproblems solved earlier in the loop:
        k_ > K/2: the last +1 neuron is nonempty; if k_ - 1 was tried, every -1 neuron is
                  nonempty (a network with an empty -1 neuron is also in k_ - 1), otherwise the
                  last -1 neuron is.
        k_ < K/2: the last -1 neuron is nonempty; if k_ + 1 was tried, every +1 neuron is
                  nonempty (a network with an empty +1 neuron is also in k_ + 1), otherwise the
                  last +1 neuron is.
        k_ = K/2: the last -1 neuron and the last +1 neuron are nonempty.
        Exact for any loop order: of the subproblems k_ in [n-, n- + e] that can hold a network
        (n- nonempty -1 neurons, e empty ones), the first one tried has no 'all nonempty'
        constraint on a block holding an empty neuron."""
    last_neg = [k_ - 1] if k_ >= 1 else []           # last -1 neuron, if any
    last_pos = [K - 1] if k_ < K else []             # last +1 neuron, if any
    if variant == 'a':
        neurons = list(range(k_)) + last_pos
    elif 2 * k_ > K:
        neurons = (list(range(k_)) if k_ - 1 in tried else last_neg) + last_pos
    elif 2 * k_ < K:
        neurons = last_neg + (list(range(k_, K)) if k_ + 1 in tried else last_pos)
    else:
        neurons = last_neg + last_pos
    for k in sorted(set(neurons)):
        _nonempty(m, t, d, k)


def _remaining(deadline):
    """Seconds left before the wall deadline or the CPU deadline, whichever is closer."""
    rems = []
    if deadline is not None:
        rems.append(deadline - time.time())
    if CPU_DEADLINE is not None:
        rems.append(CPU_DEADLINE - time.process_time())
    return min(rems) if rems else None


def _callback(model, where):
    if where == GRB.Callback.MIPSOL and hasattr(model, '_lazy_bounds'):
        values = model.cbGetSolution([var for var, _ in model._lazy_bounds])
        for value, (var, bound) in zip(values, model._lazy_bounds):
            if value > bound:
                model.cbLazy(var <= bound)
            elif value < -bound:
                model.cbLazy(var >= -bound)
    if CPU_DEADLINE is not None:
        limit = CPU_DEADLINE if SUB_CPU_DEADLINE is None else min(CPU_DEADLINE, SUB_CPU_DEADLINE)
        if time.process_time() >= limit:
            model.terminate()


def _optimize(m, timeout_seconds, deadline, log_file, lp_file, cutoff=None):
    rem = None if deadline is None else deadline - time.time()   # wall time only
    m.setParam('TimeLimit', timeout_seconds if rem is None else max(min(timeout_seconds, rem), 1.0))
    if cutoff is not None and np.isfinite(cutoff):
        m.setParam('Cutoff', cutoff)
    if log_file is not None:
        m.setParam('LogFile', log_file)
    if lp_file is not None:
        m.write(lp_file)
    if CPU_DEADLINE is not None or hasattr(m, '_lazy_bounds'):
        m.optimize(_callback)
    else:
        m.optimize()


def _bounds_and_status(m):
    sol = m.SolCount > 0
    UB = float(m.ObjVal) if sol and np.isfinite(m.ObjVal) else float('inf')
    try:
        LB = float(m.ObjBound) if np.isfinite(m.ObjBound) else None
    except Exception:
        LB = None
    # INTERRUPTED only comes from the CPU-time callback, so it is a time limit too
    status = {GRB.OPTIMAL: "Optimal", GRB.TIME_LIMIT: "TimeLimit", GRB.INTERRUPTED: "TimeLimit",
              GRB.INFEASIBLE: "Infeasible", GRB.INF_OR_UNBD: "Infeasible",
              GRB.CUTOFF: "Cutoff"}.get(m.status, "Unknown")
    return sol, UB, LB, status


def _extract_W(W, d, K):
    return np.array([[W[i, k].X for k in range(K)] for i in range(d + 1)])


def _finish(m, W_out, v_out):
    """Collect stats and free the model (W/v must already be numpy arrays: gurobipy
    Var objects go dead once the model is disposed)."""
    _, UB, LB, status = _bounds_and_status(m)
    nodes, runtime = int(m.NodeCount), float(m.Runtime)
    m.dispose()
    return W_out, v_out, UB, status, nodes, runtime, LB


def _k_range(K, classification):
    """k' = number of neurons with v = -1.  For classification, k' = 0 (f >= 0) and
    k' = K (f <= 0) can never satisfy the margin on both classes, so they're skipped."""
    return range(1, K) if classification else range(0, K + 1)


# ── formulations ─────────────────────────────────────────────────────────────

# MINLP1 : Fischetti & Jo  (v continuous, sparsity on u = W * v)
def MINLP1(X, y, K, w_Bound, b_Bound, v_Bound, *, timeout_seconds, deadline=None,
           log_file=None, lp_file=None, threads=None, classification=False, margin=1.0,
           indicators=False, objective_bound=None):
    N, d = X.shape
    tgt = _targets(y, classification)
    m = _new_model(threads, nonconvex=True)

    W = _add_W(m, d, K, w_Bound, b_Bound, indicators)
    v = m.addVars(K, lb=-v_Bound, ub=v_Bound, name="v")
    p = m.addVars(N, K, lb=0.0, name="p")
    q = m.addVars(N, K, lb=0.0, name="q")
    z = m.addVars(N, K, vtype=GRB.BINARY, name="z")
    # The W bounds, including lazy ones, and |v| <= v_Bound imply the u bounds.
    uw = _initial_bound(w_Bound, indicators) * v_Bound
    ub = _initial_bound(b_Bound, indicators) * v_Bound
    u = m.addVars(d + 1, K, lb=-uw, ub=uw, name="u")
    for k in range(K):
        u[d, k].lb, u[d, k].ub = -ub, ub
    t = m.addVars(d + 1, K, vtype=GRB.BINARY, name="t")

    _add_objective(m, t, objective_bound)
    M_n = None if indicators else _big_M(X, w_Bound, b_Bound)
    _add_relu(m, W, p, q, z, X, d, K, N, M_n)
    for n in range(N):
        _add_output(m, gp.quicksum(p[n, k] * v[k] for k in range(K)), tgt[n],
                    classification, margin, quadratic=True)
    for i in range(d + 1):
        for k in range(K):
            m.addQConstr(u[i, k] == W[i, k] * v[k])
    _add_sparsity(m, u, t, d, K, w_Bound * v_Bound, b_Bound * v_Bound, indicators)

    _optimize(m, timeout_seconds, deadline, log_file, lp_file)
    W_out = v_out = None
    if m.SolCount > 0:
        # ReLU is positively homogeneous: fold |v_k| into column k so that, as for the
        # other formulations, v is in {-1,+1}^K and W holds the path products v_k [w_k, b_k]
        v_val = np.array([v[k].X for k in range(K)])
        W_out = _extract_W(W, d, K) * np.abs(v_val)
        W_out[np.abs(W_out) <= EPS] = 0.0
        v_out = np.where(v_val < 0, -1.0, 1.0)
    return _finish(m, W_out, v_out)


# MINLP2 : Normalized Output Weight  (v = 2v' - 1, v' binary, bilinear p * v')
def MINLP2(X, y, K, w_Bound, b_Bound, *, timeout_seconds, deadline=None,
           log_file=None, lp_file=None, threads=None, classification=False, margin=1.0,
           indicators=False, objective_bound=None):
    N, d = X.shape
    tgt = _targets(y, classification)
    m = _new_model(threads, nonconvex=True)
    W, p, t, _, _ = _add_hidden(m, X, K, w_Bound, b_Bound, indicators, objective_bound)
    v_ = m.addVars(K, vtype=GRB.BINARY, name="v'")
    for n in range(N):
        _add_output(m, gp.quicksum(p[n, k] * (2 * v_[k] - 1) for k in range(K)), tgt[n],
                    classification, margin, quadratic=True)
    _add_sparsity(m, W, t, d, K, w_Bound, b_Bound, indicators)

    _optimize(m, timeout_seconds, deadline, log_file, lp_file)
    W_out = v_out = None
    if m.SolCount > 0:
        W_out = _extract_W(W, d, K)
        v_out = np.array([2 * round(v_[k].X) - 1 for k in range(K)], dtype=float)
    return _finish(m, W_out, v_out)


# MILP1 : McCormick  (r = p * v' linearized)
def MILP1(X, y, K, w_Bound, b_Bound, *, timeout_seconds, deadline=None,
          log_file=None, lp_file=None, threads=None, classification=False, margin=1.0,
          indicators=False, objective_bound=None):
    N, d = X.shape
    tgt = _targets(y, classification)
    m = _new_model(threads)
    W, p, t, _, M_n = _add_hidden(m, X, K, w_Bound, b_Bound, indicators, objective_bound)
    v_ = m.addVars(K, vtype=GRB.BINARY, name="v'")
    r = m.addVars(N, K, lb=0.0, name="r")
    for n in range(N):
        _add_output(m, gp.quicksum(2 * r[n, k] - p[n, k] for k in range(K)), tgt[n],
                    classification, margin)
        for k in range(K):
            if indicators:
                m.addGenConstrIndicator(v_[k], 0, r[n, k] == 0)
                m.addGenConstrIndicator(v_[k], 1, r[n, k] == p[n, k])
            else:
                m.addConstr(r[n, k] <= M_n[n] * v_[k])
                m.addConstr(p[n, k] - M_n[n] * (1 - v_[k]) <= r[n, k])
            m.addConstr(r[n, k] <= p[n, k])
    _add_sparsity(m, W, t, d, K, w_Bound, b_Bound, indicators)

    _optimize(m, timeout_seconds, deadline, log_file, lp_file)
    W_out = v_out = None
    if m.SolCount > 0:
        W_out = _extract_W(W, d, K)
        v_out = np.array([2 * round(v_[k].X) - 1 for k in range(K)], dtype=float)
    return _finish(m, W_out, v_out)


def _solve_k(X, tgt, K, k_, *, w_Bound, b_Bound, lex, timeout_seconds, deadline,
             log_file, lp_file, threads, classification, margin, cutoff,
             activation_trick=False, nonzero_neurons=None, tried=(),
             indicators=False, objective_bound=None):
    """One k' subproblem: v fixed to (-1,...,-1, +1,...,+1) with k_ minus signs.
    nonzero_neurons: None, 'a' (MILP5a) or 'b' (MILP5b), see _nonzero_neurons; tried = the
    subproblems k' already solved to completion in this loop (used by 'b')."""
    N, d = X.shape
    v = np.array([-1.0] * k_ + [1.0] * (K - k_))
    m = _new_model(threads)
    W, p, t, z, _ = _add_hidden(m, X, K, w_Bound, b_Bound, indicators, objective_bound)
    for n in range(N):
        _add_output(m, gp.quicksum(v[k] * p[n, k] for k in range(K)), tgt[n],
                    classification, margin)
    _add_sparsity(m, W, t, d, K, w_Bound, b_Bound, indicators)
    if lex:
        _add_lex(m, t, d, K, k_)
    if activation_trick:
        _activation_trick(m, z, t, d, K, N)
    if nonzero_neurons and (tgt > 0).any() and (tgt < 0).any():    # both labels only
        _nonzero_neurons(m, t, d, K, k_, nonzero_neurons, set(tried))
    _optimize(m, timeout_seconds, deadline, log_file, lp_file, cutoff)
    W_out = _extract_W(W, d, K) if m.SolCount > 0 else None
    return _finish(m, W_out, v)


def _symmetry_loop(X, y, K, *, w_Bound, b_Bound, lex, timeout_seconds, deadline,
                   log_file, lp_file, threads, classification, margin,
                   activation_trick=False, nonzero_neurons=None, time_policy=False,
                   indicators=False, objective_bound=None):
    """MILP2 / MILP3 / MILP4 / MILP5a / MILP5b / MILP6: solve one subproblem per k' (closest to
    K/2 first), each with a cutoff at the best objective so far; the best one over all k' is
    returned. nonzero_neurons: None, 'a' or 'b' (see _nonzero_neurons).

    time_policy (MILP6): only k' = 1..K-1 are solved (k' = 0 and K are infeasible when both
    labels occur; with one label the optimum, a single constant neuron, is also found in some
    1 <= k' <= K-1). Each subproblem i gets its own time limit, remaining budget x w_i / (sum of
    w_j over the subproblems not solved yet), with the weights SUBPROBLEM_WEIGHTS[K] in the
    order solved. Time left over by a subproblem that ends early is thus shared among the
    remaining ones in proportion to their weights. A subproblem stopped at its own limit does
    not end the loop, and since every subproblem is then tried, the returned lower bound (the
    minimum over the subproblems) is valid.

    Each subproblem is recorded in LAST_SUBPROBLEMS (k', status, CPU and Gurobi time, time
    limit, nodes, UB, LB), which the caller may save."""
    global SUB_CPU_DEADLINE
    tgt = _targets(y, classification)
    mid = K // 2
    k_order = sorted(_k_range(K, classification), key=lambda k_: (abs(k_ - mid), k_ < mid))
    weights = None
    if time_policy:
        k_order = [k_ for k_ in k_order if 1 <= k_ <= K - 1]
        weights = SUBPROBLEM_WEIGHTS.get(K)
        if weights is None or len(weights) != len(k_order):
            print(f'MILP6: no subproblem weights for K = {K}; using equal weights')
            weights = [1.0] * len(k_order)

    best = (float('inf'), None, None)
    global_lb, total_nodes, total_time = None, 0, 0.0
    any_timelimit = skipped = False
    tried = []                  # subproblems solved to completion so far (for MILP5b)
    LAST_SUBPROBLEMS.clear()

    for pos, k_ in enumerate(k_order):
        rem = _remaining(deadline)
        # stop when the budget is (almost) used up; MILP6 plans small slices for the last
        # subproblems (25/900 of the budget each at K = 10), so it only stops below 0.5 s
        if rem is not None and rem < (0.5 if weights is not None else 5.0):
            skipped = True
            break
        stem_log = f"{os.path.splitext(log_file)[0]}_k{k_}.log" if log_file else None
        stem_lp = f"{os.path.splitext(lp_file)[0]}_k{k_}.lp" if lp_file else None
        # the objective is an integer, so a cutoff of best - 0.5 keeps only strictly better
        cutoff = round(best[0]) - 0.999 if best[0] < float('inf') else None
        limit, sub_timeout = None, timeout_seconds
        if weights is not None:
            if rem is None:
                raise ValueError('MILP6 needs a time budget (deadline or CPU_DEADLINE)')
            limit = rem * weights[pos] / sum(weights[pos:])
            if CPU_DEADLINE is not None:
                SUB_CPU_DEADLINE = time.process_time() + limit
            else:
                sub_timeout = min(timeout_seconds, limit)
        cpu0 = time.process_time()
        try:
            W, v, UB, status, nodes, runtime, LB = _solve_k(
                X, tgt, K, k_, w_Bound=w_Bound, b_Bound=b_Bound, lex=lex,
                timeout_seconds=sub_timeout, deadline=deadline, log_file=stem_log,
                lp_file=stem_lp, threads=threads, classification=classification,
                margin=margin, cutoff=cutoff, activation_trick=activation_trick,
                nonzero_neurons=nonzero_neurons, tried=tried,
                indicators=indicators, objective_bound=objective_bound)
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
        status = "NoSolution"   # every k' infeasible (e.g. classification with K = 1);
                                # same label as old formulation_new.py and compare.py's HiGHS path
    else:
        status = "Unknown"
    return W, v, UB, status, total_nodes, total_time, global_lb


# MILP2 : Symmetry Handling (Output Weight Enumeration)
def MILP2(X, y, K, w_Bound, b_Bound, *, timeout_seconds, deadline=None,
          log_file=None, lp_file=None, threads=None, classification=False, margin=1.0,
          indicators=False, objective_bound=None):
    return _symmetry_loop(X, y, K, w_Bound=w_Bound, b_Bound=b_Bound, lex=False,
                          timeout_seconds=timeout_seconds, deadline=deadline,
                          log_file=log_file, lp_file=lp_file, threads=threads,
                          indicators=indicators, objective_bound=objective_bound,
                          classification=classification, margin=margin)


# MILP3 : Lexicographic Symmetry Breaking
def MILP3(X, y, K, w_Bound, b_Bound, *, timeout_seconds, deadline=None,
          log_file=None, lp_file=None, threads=None, classification=False, margin=1.0,
          indicators=False, objective_bound=None):
    return _symmetry_loop(X, y, K, w_Bound=w_Bound, b_Bound=b_Bound, lex=True,
                          timeout_seconds=timeout_seconds, deadline=deadline,
                          log_file=log_file, lp_file=lp_file, threads=threads,
                          indicators=indicators, objective_bound=objective_bound,
                          classification=classification, margin=margin)


# MILP4 : MILP3 + activation trick  (z_nk <= sum_i t_ik)
def MILP4(X, y, K, w_Bound, b_Bound, *, timeout_seconds, deadline=None,
          log_file=None, lp_file=None, threads=None, classification=False, margin=1.0,
          indicators=False, objective_bound=None):
    return _symmetry_loop(X, y, K, w_Bound=w_Bound, b_Bound=b_Bound, lex=True,
                          timeout_seconds=timeout_seconds, deadline=deadline,
                          log_file=log_file, lp_file=lp_file, threads=threads,
                          indicators=indicators, objective_bound=objective_bound,
                          classification=classification, margin=margin,
                          activation_trick=True)


# MILP5a : MILP4 + nonempty neurons (every v = -1 neuron and the last v = +1 neuron have a
#          nonzero parameter; added only when the sample has both labels)
def MILP5a(X, y, K, w_Bound, b_Bound, *, timeout_seconds, deadline=None,
           log_file=None, lp_file=None, threads=None, classification=False, margin=1.0,
           indicators=False, objective_bound=None):
    return _symmetry_loop(X, y, K, w_Bound=w_Bound, b_Bound=b_Bound, lex=True,
                          timeout_seconds=timeout_seconds, deadline=deadline,
                          log_file=log_file, lp_file=lp_file, threads=threads,
                          indicators=indicators, objective_bound=objective_bound,
                          classification=classification, margin=margin,
                          activation_trick=True, nonzero_neurons='a')


# MILP5b : MILP4 + nonempty neurons placed by the order of the subproblems (empty neurons go to
#          the side tried first; see _nonzero_neurons; only when the sample has both labels)
def MILP5b(X, y, K, w_Bound, b_Bound, *, timeout_seconds, deadline=None,
           log_file=None, lp_file=None, threads=None, classification=False, margin=1.0,
           indicators=False, objective_bound=None):
    return _symmetry_loop(X, y, K, w_Bound=w_Bound, b_Bound=b_Bound, lex=True,
                          timeout_seconds=timeout_seconds, deadline=deadline,
                          log_file=log_file, lp_file=lp_file, threads=threads,
                          indicators=indicators, objective_bound=objective_bound,
                          classification=classification, margin=margin,
                          activation_trick=True, nonzero_neurons='b')


# MILP6 : MILP5b + a time limit per k' subproblem (SUBPROBLEM_WEIGHTS: most time for the first
#         subproblems, spare time shared proportionally), k' = 1..K-1 only; a subproblem that
#         hits its limit does not end the loop
def MILP6(X, y, K, w_Bound, b_Bound, *, timeout_seconds, deadline=None,
          log_file=None, lp_file=None, threads=None, classification=False, margin=1.0,
          indicators=False, objective_bound=None):
    return _symmetry_loop(X, y, K, w_Bound=w_Bound, b_Bound=b_Bound, lex=True,
                          timeout_seconds=timeout_seconds, deadline=deadline,
                          log_file=log_file, lp_file=lp_file, threads=threads,
                          indicators=indicators, objective_bound=objective_bound,
                          classification=classification, margin=margin,
                          activation_trick=True, nonzero_neurons='b', time_policy=True)


# ── single-k' solvers (for parallel HTCondor jobs) ───────────────────────────

def MILP2_k(X, y, K, *, k_prime, w_Bound, b_Bound, timeout_seconds, deadline=None,
            log_file=None, lp_file=None, cutoff=None, threads=None,
            classification=False, margin=1.0):
    return _solve_k(X, _targets(y, classification), K, k_prime, w_Bound=w_Bound,
                    b_Bound=b_Bound, lex=False, timeout_seconds=timeout_seconds,
                    deadline=deadline, log_file=log_file, lp_file=lp_file, threads=threads,
                    classification=classification, margin=margin, cutoff=cutoff)


def MILP3_k(X, y, K, *, k_prime, w_Bound, b_Bound, timeout_seconds, deadline=None,
            log_file=None, lp_file=None, cutoff=None, threads=None,
            classification=False, margin=1.0):
    return _solve_k(X, _targets(y, classification), K, k_prime, w_Bound=w_Bound,
                    b_Bound=b_Bound, lex=True, timeout_seconds=timeout_seconds,
                    deadline=deadline, log_file=log_file, lp_file=lp_file, threads=threads,
                    classification=classification, margin=margin, cutoff=cutoff)


# ── solution statistics ──────────────────────────────────────────────────────

def decision(W, v, X):
    """f(x) = sum_k v_k relu(w_k . x + b_k).  W: (d+1, K), v: (K,)."""
    return np.maximum(X @ W[:-1] + W[-1], 0.0) @ np.asarray(v, dtype=float)


def predict(W, v, X, classification=False):
    """Regression: f(x).  Classification: label in {0, 1}, 1 iff f(x) > 0."""
    f = decision(W, v, X)
    return (f > 0).astype(int) if classification else f


def mse(W, v, X, y):
    return float(np.mean((decision(W, v, X) - np.asarray(y, dtype=float)) ** 2))


def accuracy(W, v, X, y):
    """Fraction classified correctly; y in {0, 1} or {-1, +1}."""
    return float(np.mean(np.sign(decision(W, v, X)) == to_sign(y)))


def min_margin(W, v, X, y):
    """min_n s_n f(x^n); >= margin means every training point is outside the margin."""
    return float(np.min(to_sign(y) * decision(W, v, X)))


def count_weights(W, eps=EPS):
    return int(np.sum(np.abs(W) > eps))


def count_neurons(W, eps=EPS):
    return int(np.sum(np.any(np.abs(W) > eps, axis=0)))
