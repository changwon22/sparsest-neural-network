"""Sparsest one-hidden-layer ReLU network fitting (X, y): min sum t (nonzero weights).

    MINLP1          Fischetti & Jo: v continuous, sparsity on u = w v
    MINLP2          v = 2v' - 1, v' binary
    MILP1           MINLP2 with r = p v' linearized (McCormick)
    MILP2           enumerate k' = #{k : v_k = -1}, v fixed per k'
    MILP3           MILP2 + lexicographic symmetry breaking
    MILP4           MILP3 + active neuron  z <= sum_i t
    MILP_customize  MILP4 + custom()
    *_k             one k' subproblem

Every model is called with an instance id (instances.py), a time limit in seconds and
whether to use the warm start:
    W, v, obj, status, nodes, runtime, LB = MILP3(1, 600, True)
Optional: threads (Gurobi cores), log_file (Gurobi log), info (dict filled with extra
stats).  K, bounds and warm start come from the instance (see _load): the benchmark's
if it found an exact fit, else the theoretical bounds without warm start.
MILP2, MILP3, MILP4, MILP_customize solve one subproblem per k'; they take a 4th argument,
sub_timeout_seconds, the limit per subproblem (timeout_seconds is the total):
    MILP3(1, 3600, True, 600)
Warm start (warm_start_sol.py): the benchmark network in the model's variables, checked in
Gurobi first (_use_start) and used only if feasible.  MINLP1, MINLP2, MILP1 get it as a
start solution.  The k' models solve the benchmark's own k' first with it as start
solution, then the others (middle-first) with cutoff = best objective so far - 0.5.

Weights W[i, k]: i = 0 bias, i = 1..d inputs.  Each constraint function's docstring
gives its formula.
"""

import os
import time
import numpy as np
import gurobipy as gp
from gurobipy import GRB

from warm_start_sol import warm_start_sol

EPS = 1e-6     # |weight| <= EPS counts as zero

'''
Decisions to make
-Weight Bounds: decided: benchmark bounds (2 x max |weight|), theoretical bounds
 (theory_bounds.py) when the benchmark found no exact fit
-Solve (K-1) Sequentially? or Parallelly(using HTCondor)
 (sequential: MILP2-4;  parallel: MILP2_k-4_k, run.py --k_prime)
'''

def objective(m, t):
    m.setObjective(gp.quicksum(t.values()), GRB.MINIMIZE)

def variables(m, N, d, K, w_Bound, b_Bound):
    # W[i,k]: weight, i = 0 bias
    W = {}
    for i in range(d + 1):
        for k in range(K):
            B = b_Bound if i == 0 else w_Bound
            W[i, k] = m.addVar(lb=-B, ub=B, vtype=GRB.CONTINUOUS, name=f"w[{i},{k+1}]")

    # p[n,k]: ReLU output (positive part)
    p = {}
    for n in range(N):
        for k in range(K):
            p[n, k] = m.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f"p[{n+1},{k+1}]")

    # q[n,k]: negative part
    q = {}
    for n in range(N):
        for k in range(K):
            q[n, k] = m.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f"q[{n+1},{k+1}]")

    # z[n,k]: neuron k active on point n
    z = {}
    for n in range(N):
        for k in range(K):
            z[n, k] = m.addVar(vtype=GRB.BINARY, name=f"z[{n+1},{k+1}]")

    # t[i,k]: weight w_ik nonzero
    t = {}
    for i in range(d + 1):
        for k in range(K):
            t[i, k] = m.addVar(vtype=GRB.BINARY, name=f"t[{i},{k+1}]")

    return W, p, q, z, t


# ══ MINLP1 : Fischetti & Jo  (v continuous, sparsity on u = W * v) ═══════════

def MINLP1(id, timeout_seconds, warm_start=True, *, threads=None, log_file=None, info=None):
    X, y, K, w_Bound, b_Bound, v_Bound = _load(id, info)
    N, d = X.shape
    m = _new_model(threads, nonconvex=True, log_file=log_file)

    W, p, q, z, t = variables(m, N, d, K, w_Bound, b_Bound)
    v = _vars1(m, K, "v", lb=-v_Bound, ub=v_Bound)
    u_Bw, u_Bb = w_Bound * v_Bound, b_Bound * v_Bound
    u = _weight_vars(m, d, K, "u", u_Bw, u_Bb)

    objective(m, t)
    preactivation(m, X, W, p, q)
    pq_bigM(m, p, q, z, _big_M(X, w_Bound, b_Bound))
    output_fit(m, [gp.quicksum(p[n, k] * v[k] for k in range(K)) for n in range(N)],
               y, quadratic=True)
    u_product(m, u, W, v)
    indicator(m, u, t, u_Bw, u_Bb)

    sol = warm_start_sol(id, "MINLP1") if warm_start else None
    ws_obj = _use_start(m, sol, dict(W=W, p=p, q=q, z=z, t=t, v=v, u=u), info)

    _optimize(m, timeout_seconds)
    W_out = v_out = None
    extra = {}
    if m.SolCount > 0:
        # fold |v_k| into W so that v is in {-1,+1}
        v_val = np.array([v[k].X for k in range(K)])
        W_raw = _extract_W(W, d, K)
        W_out = W_raw * np.abs(v_val)
        W_out[np.abs(W_out) <= EPS] = 0.0
        v_out = np.where(v_val < 0, -1.0, 1.0)
        extra = dict(t=_extract_t(t, d, K), W_raw=W_raw, v_raw=v_val)
    extra["warm_start_obj"] = ws_obj
    return _finish(m, W_out, v_out, info, **extra)


def preactivation(m, X, W, p, q):
    """split:  w_0k + sum_{i=1..d} w_ik x_i^n = p_k^n - q_k^n   (w_0k = bias b_k)."""
    N, d = X.shape
    K = len(W) // (d + 1)
    for n in range(N):
        for k in range(K):
            m.addConstr(W[0, k] + gp.quicksum(W[i, k] * X[n, i - 1] for i in range(1, d + 1))
                        == p[n, k] - q[n, k], name=_nm("split", n, k))


def pq_bigM(m, p, q, z, M_n):
    """bigM_p:  p_k^n <= M_n z_k^n;   bigM_q:  q_k^n <= M_n (1 - z_k^n)."""
    for (n, k) in p:
        m.addConstr(p[n, k] <= M_n[n] * z[n, k], name=_nm("bigM_p", n, k))
        m.addConstr(q[n, k] <= M_n[n] * (1 - z[n, k]), name=_nm("bigM_q", n, k))


def output_fit(m, f, y, quadratic=False):
    """fit:  f(x^n) == y_n.   f: list of N output expressions."""
    add = m.addQConstr if quadratic else m.addConstr
    for n, expr in enumerate(f):
        add(expr == float(y[n]), name=_nm("fit", n))   # float(): numpy scalar * expr broadcasts


def u_product(m, u, W, v):
    """u:  u_ik = w_ik v_k  (bilinear)."""
    for (i, k) in u:
        m.addQConstr(u[i, k] == W[i, k] * v[k], name=_nm_ik("u", i, k))


def indicator(m, Y, t, B_w, B_b):
    """ind:  -B t_ik <= Y_ik <= B t_ik,  B = B_b on the bias row i = 0, else B_w.
    Y = u in MINLP1, Y = w in all other formulations."""
    for (i, k) in Y:
        B = B_b if i == 0 else B_w
        m.addConstr(-B * t[i, k] <= Y[i, k], name=_nm_ik("ind_lb", i, k))
        m.addConstr(Y[i, k] <= B * t[i, k], name=_nm_ik("ind_ub", i, k))


# ══ MINLP2 : normalized output weight  (v = 2v' - 1, v' binary; no new constraints) ══

def MINLP2(id, timeout_seconds, warm_start=True, *, threads=None, log_file=None, info=None):
    X, y, K, w_Bound, b_Bound, _ = _load(id, info)
    N, d = X.shape
    m = _new_model(threads, nonconvex=True, log_file=log_file)

    W, p, q, z, t = variables(m, N, d, K, w_Bound, b_Bound)
    vp = _vars1(m, K, "vprime", vtype=GRB.BINARY)

    objective(m, t)
    preactivation(m, X, W, p, q)
    pq_bigM(m, p, q, z, _big_M(X, w_Bound, b_Bound))
    output_fit(m, [gp.quicksum(p[n, k] * (2 * vp[k] - 1) for k in range(K))
                   for n in range(N)], y, quadratic=True)
    indicator(m, W, t, w_Bound, b_Bound)

    sol = warm_start_sol(id, "MINLP2") if warm_start else None
    ws_obj = _use_start(m, sol, dict(W=W, p=p, q=q, z=z, t=t, vprime=vp), info)

    _optimize(m, timeout_seconds)
    W_out, extra = _solution(m, W, t, d, K)
    v_out = _vprime_to_v(vp, K) if W_out is not None else None
    extra["warm_start_obj"] = ws_obj
    return _finish(m, W_out, v_out, info, **extra)


# ══ MILP1 : McCormick  (r = p * v' linearized; adds: mccormick) ══════════════

def MILP1(id, timeout_seconds, warm_start=True, *, threads=None, log_file=None, info=None):
    X, y, K, w_Bound, b_Bound, _ = _load(id, info)
    N, d = X.shape
    M_n = _big_M(X, w_Bound, b_Bound)
    m = _new_model(threads, log_file=log_file)

    W, p, q, z, t = variables(m, N, d, K, w_Bound, b_Bound)
    vp = _vars1(m, K, "vprime", vtype=GRB.BINARY)
    r = _vars2(m, N, K, "r", lb=0.0)

    objective(m, t)
    preactivation(m, X, W, p, q)
    pq_bigM(m, p, q, z, M_n)
    output_fit(m, [gp.quicksum(2 * r[n, k] - p[n, k] for k in range(K))
                   for n in range(N)], y)
    mccormick(m, r, p, vp, M_n)
    indicator(m, W, t, w_Bound, b_Bound)

    sol = warm_start_sol(id, "MILP1") if warm_start else None
    ws_obj = _use_start(m, sol, dict(W=W, p=p, q=q, z=z, t=t, vprime=vp, r=r), info)

    _optimize(m, timeout_seconds)
    W_out, extra = _solution(m, W, t, d, K)
    v_out = _vprime_to_v(vp, K) if W_out is not None else None
    extra["warm_start_obj"] = ws_obj
    return _finish(m, W_out, v_out, info, **extra)


def mccormick(m, r, p, vp, M_n):
    """mc_v:  r <= M_n v';   mc_lb:  p - M_n (1 - v') <= r;   mc_ub:  r <= p."""
    for (n, k) in r:
        m.addConstr(r[n, k] <= M_n[n] * vp[k], name=_nm("mc_v", n, k))
        m.addConstr(p[n, k] - M_n[n] * (1 - vp[k]) <= r[n, k], name=_nm("mc_lb", n, k))
        m.addConstr(r[n, k] <= p[n, k], name=_nm("mc_ub", n, k))


# ══ MILP2 : output-weight enumeration  (v fixed per k'; no new constraints) ═══
#
# k' = number of neurons with v_k = -1, so v = (-1,...,-1, +1,...,+1).  For each k' the
# problem is a MILP (a "subproblem").  MILP2, MILP3, MILP4 and MILP_customize solve one
# subproblem per k' (k_loop) and keep the best; they differ only in the extra constraints
# each subproblem gets (use_lex, use_active, use_custom).  The *_k models solve a single
# k' (single_k), e.g. as separate parallel jobs.

def MILP2(id, timeout_seconds, warm_start=True, sub_timeout_seconds=None, *, threads=None,
          log_file=None, info=None):
    return k_loop("MILP2", id, timeout_seconds, warm_start, sub_timeout_seconds,
                  use_lex=False, use_active=False,
                  threads=threads, log_file=log_file, info=info)


def MILP2_k(id, timeout_seconds, warm_start=True, *, k_prime, cutoff=None, threads=None,
            log_file=None, info=None):
    return single_k("MILP2_k", id, timeout_seconds, warm_start, k_prime, cutoff,
                    use_lex=False, use_active=False,
                    threads=threads, log_file=log_file, info=info)


def k_loop(name, id, timeout_seconds, warm_start, sub_timeout_seconds, *, use_lex,
           use_active, use_custom=False, threads=None, log_file=None, info=None):
    """Solve one subproblem per k' and return the best one.
    timeout_seconds: total; sub_timeout_seconds: per subproblem (None: no own limit).
    Warm start: the benchmark network fits only the subproblem of its own k' (k_s).  That
    subproblem is solved first, with the network as start solution if Gurobi finds it
    feasible (no cutoff); the others follow middle-first, each with cutoff = best so far
    - 0.5."""
    X, y, K, w_Bound, b_Bound, _ = _load(id, info)
    deadline = time.time() + timeout_seconds
    sub_limit = timeout_seconds if sub_timeout_seconds is None else sub_timeout_seconds

    # 1. order of k': the warm start's k' first, then most balanced signs first
    #    (k' closest to K/2)
    mid = K // 2
    k_order = sorted(_k_range(K, y), key=lambda k_: (abs(k_ - mid), k_ < mid))
    sol = warm_start_sol(id, name) if warm_start else None
    best_obj, best, k_s = float("inf"), None, None
    if sol is not None:
        k_s = sol["k_prime"]
        if k_s in k_order:
            k_order = [k_s] + [k_ for k_ in k_order if k_ != k_s]
        elif _network_feasible(X, y, sol, w_Bound, b_Bound, threads, info, log_file):
            best_obj, best = sol["obj"], (sol["W"], sol["v"], None)   # upper bound only

    # 2. solve in that order; k_s with the warm start, the others with cutoff = best so far
    #    - 0.5 (integer objective: only strictly better solutions)
    subs = []
    for k_ in k_order:
        if deadline - time.time() < 5.0:                       # total time used up
            subs.append(dict(k_prime=k_, status="NotStarted", obj=float("inf"), bound=0.0,
                             nodes=0, runtime=0.0))
            continue
        first = k_ == k_s
        cutoff = None if first or best_obj == float("inf") else best_obj - 0.5
        sub = {}
        W, v, obj, *_ = subproblem(
            X, y, K, k_, w_Bound, b_Bound, use_lex, use_active, use_custom,
            sub_limit, deadline, cutoff, start=sol if first else None, threads=threads,
            log_file=f"{os.path.splitext(log_file)[0]}_kp{k_}.log" if log_file else None,
            info=sub)
        subs.append(sub)
        if first and info is not None:
            info["warm_start_check"] = sub.get("warm_start_check")
        if W is not None and obj <= best_obj:
            best_obj, best = obj, (W, v, sub)

    # 3. lower bound and status of the whole loop
    LB, status = _combine(subs, best_obj, best is not None)
    nodes = sum(s["nodes"] for s in subs)
    runtime = sum(s["runtime"] for s in subs)
    W, v, best_sub = best if best is not None else (None, None, None)
    if info is not None:
        ws_ok = info.get("warm_start_check") == "feasible"
        info.update(status=status, obj=best_obj, bound=LB, nodes=nodes, runtime=runtime,
                    subproblems=subs, warm_start_k_prime=k_s,
                    warm_start_obj=sol["obj"] if sol is not None and ws_ok else None,
                    best_from="subproblem" if best_sub is not None else
                              ("warm start" if best is not None else None))
        if best_sub is not None:
            info.update(k_prime=best_sub["k_prime"], t=best_sub.get("t"), L=best_sub.get("L"))
    return W, v, best_obj, status, nodes, runtime, LB


def single_k(name, id, timeout_seconds, warm_start, k_prime, cutoff, *, use_lex, use_active,
             use_custom=False, threads=None, log_file=None, info=None):
    """Solve the subproblem of one k'.  cutoff: best objective known so far; only strictly
    better solutions are searched (integer objective: Gurobi cutoff - 0.5).
    Warm start (if Gurobi finds it feasible): the start solution if k_prime is its k' (and
    no smaller cutoff is given), otherwise its objective is used as cutoff.
    Status "Cutoff": nothing better for this k'."""
    X, y, K, w_Bound, b_Bound, _ = _load(id, info)
    sol = warm_start_sol(id, name) if warm_start else None
    start = None
    if sol is not None:
        if sol["k_prime"] == k_prime and (cutoff is None or cutoff >= sol["obj"]):
            start, cutoff = sol, None
        elif _network_feasible(X, y, sol, w_Bound, b_Bound, threads, info, log_file):
            cutoff = sol["obj"] if cutoff is None else min(cutoff, sol["obj"])
            if info is not None:
                info["warm_start_obj"] = sol["obj"]
    return subproblem(X, y, K, k_prime, w_Bound, b_Bound, use_lex, use_active, use_custom,
                      timeout_seconds, None, None if cutoff is None else cutoff - 0.5,
                      start=start, threads=threads, log_file=log_file, info=info)


def subproblem(X, y, K, k_, w_Bound, b_Bound, use_lex, use_active, use_custom,
               timeout_seconds, deadline, cutoff, *, start=None, threads=None, log_file=None,
               info=None):
    """Build and solve the MILP of one k': v = (-1,...,-1, +1,...,+1) with k_ minus signs."""
    N, d = X.shape
    v = np.array([-1.0] * k_ + [1.0] * (K - k_))
    m = _new_model(threads, log_file=log_file)

    W, p, q, z, t = variables(m, N, d, K, w_Bound, b_Bound)

    objective(m, t)
    preactivation(m, X, W, p, q)
    pq_bigM(m, p, q, z, _big_M(X, w_Bound, b_Bound))
    output_fit(m, [gp.quicksum(v[k] * p[n, k] for k in range(K)) for n in range(N)], y)
    indicator(m, W, t, w_Bound, b_Bound)
    L = lex(m, t, d, K, k_) if use_lex else None          # MILP3, MILP4
    if use_active:
        active(m, z, t, d)                                 # MILP4
    if use_custom:
        custom(m, X, y, v, W, p, q, z, t, L, k_)           # MILP_customize

    vars_ = dict(W=W, p=p, q=q, z=z, t=t, **({"L": L} if L is not None else {}))
    ws_obj = _use_start(m, start, vars_, info)
    _optimize(m, timeout_seconds, deadline, cutoff)
    W_out, extra = _solution(m, W, t, d, K)
    if W_out is not None and L is not None:
        extra["L"] = np.array([int(round(L[k].X)) for k in range(K)])
    extra.update(k_prime=k_, log_file=log_file, cutoff=cutoff, warm_start_obj=ws_obj)
    return _finish(m, W_out, v, info, **extra)


def _combine(subs, best_obj, found):
    """Lower bound and status of a k' loop from its subproblems: each k' contributes its
    optimum (Optimal), best_obj (Cutoff: nothing better), inf (Infeasible), its bound
    (TimeLimit) or 0 (not started)."""
    lbs = []
    for s in subs:
        st = s["status"]
        if st == "Optimal":
            lbs.append(s["obj"])
        elif st == "Cutoff":
            lbs.append(best_obj)
        elif st == "Infeasible":
            lbs.append(float("inf"))
        elif st == "TimeLimit":
            lbs.append(s["bound"] if s["bound"] is not None else 0.0)
        else:
            lbs.append(0.0)
    LB = min(min(lbs) if lbs else 0.0, best_obj)
    LB = LB if np.isfinite(LB) else None

    statuses = {s["status"] for s in subs}
    if not found:
        status = "NoSolution" if statuses <= {"Infeasible"} else "TimeLimit"
    elif statuses <= {"Optimal", "Cutoff", "Infeasible"}:
        status = "Optimal"
    else:
        status = "TimeLimit"
    return LB, status


# ══ MILP3 : MILP2 + lexicographic symmetry breaking  (adds: lex) ══════════════

def MILP3(id, timeout_seconds, warm_start=True, sub_timeout_seconds=None, *, threads=None,
          log_file=None, info=None):
    return k_loop("MILP3", id, timeout_seconds, warm_start, sub_timeout_seconds,
                  use_lex=True, use_active=False,
                  threads=threads, log_file=log_file, info=info)


def MILP3_k(id, timeout_seconds, warm_start=True, *, k_prime, cutoff=None, threads=None,
            log_file=None, info=None):
    return single_k("MILP3_k", id, timeout_seconds, warm_start, k_prime, cutoff,
                    use_lex=True, use_active=False,
                    threads=threads, log_file=log_file, info=info)


def lex(m, t, d, K, k_):
    """enc:  L_k = sum_{i=1..d} 2^(i-1) t_ik;   lex:  L_k <= L_{k+1} inside each sign block."""
    L = _vars1(m, K, "L", lb=0, ub=2 ** d - 1, vtype=GRB.INTEGER)
    for k in range(K):
        m.addConstr(L[k] == gp.quicksum(2 ** (i - 1) * t[i, k] for i in range(1, d + 1)),
                    name=_nm("enc", k))
    # within each sign block: k in {1..k'-1, k'+1..K-1} (1-based)
    for k in list(range(k_ - 1)) + list(range(k_, K - 1)):
        m.addConstr(L[k] <= L[k + 1], name=_nm("lex", k))
    return L


# ══ MILP4 : MILP3 + Thiago's trick  (adds: active) ═══════════════════════════

def MILP4(id, timeout_seconds, warm_start=True, sub_timeout_seconds=None, *, threads=None,
          log_file=None, info=None):
    return k_loop("MILP4", id, timeout_seconds, warm_start, sub_timeout_seconds,
                  use_lex=True, use_active=True,
                  threads=threads, log_file=log_file, info=info)


def MILP4_k(id, timeout_seconds, warm_start=True, *, k_prime, cutoff=None, threads=None,
            log_file=None, info=None):
    return single_k("MILP4_k", id, timeout_seconds, warm_start, k_prime, cutoff,
                    use_lex=True, use_active=True,
                    threads=threads, log_file=log_file, info=info)


def active(m, z, t, d):
    """active:  z_k^n <= sum_i t_ik."""
    for (n, k) in z:
        m.addConstr(z[n, k] <= gp.quicksum(t[i, k] for i in range(d + 1)),
                    name=_nm("active", n, k))


# ══ MILP_customize : MILP4 + your own constraints  (adds: custom) ════════════

def MILP_customize(id, timeout_seconds, warm_start=True, sub_timeout_seconds=None, *,
                   threads=None, log_file=None, info=None):
    return k_loop("MILP_customize", id, timeout_seconds, warm_start, sub_timeout_seconds,
                  use_lex=True, use_active=True, use_custom=True,
                  threads=threads, log_file=log_file, info=info)


def MILP_customize_k(id, timeout_seconds, warm_start=True, *, k_prime, cutoff=None,
                     threads=None, log_file=None, info=None):
    return single_k("MILP_customize_k", id, timeout_seconds, warm_start, k_prime, cutoff,
                    use_lex=True, use_active=True, use_custom=True,
                    threads=threads, log_file=log_file, info=info)


def custom(m, X, y, v, W, p, q, z, t, L, k_):
    """Extra constraints on top of MILP4 (n, k are 0-based):
        X[n, i-1], y[n]     data
        v[k]                output weights in {-1, +1}
        W[i, k]             weights, i = 0 bias
        p, q, z[n, k]       positive / negative part, neuron active
        t[i, k]             weight nonzero
        L[k], k_            lex encoding, number of v = -1 neurons
    Example:
        N, K = len(y), len(v)
        for k in range(K):
            m.addConstr(gp.quicksum(z[n, k] for n in range(N)) >= 1, name=_nm("used", k))
    """
    pass


# ══ Feasibility check of a given network ═════════════════════════════════════

def check_feasible(X, y, W_fix, v_fix, w_Bound, b_Bound, *, timeout_seconds=60,
                   threads=None, log_file=None):
    """Is the network W_fix (d+1, K), v_fix in {-1,+1}^K feasible for the MIP constraints?
    Returns dict(feasible, status, nnz)."""
    X = np.asarray(X, dtype=float)
    W_fix = np.asarray(W_fix, dtype=float)
    v_fix = np.where(np.asarray(v_fix, dtype=float) < 0, -1.0, 1.0)
    y = np.asarray(y, dtype=float).ravel()
    N, d = X.shape
    K = W_fix.shape[1]
    m = _new_model(threads, log_file=log_file)

    W, p, q, z, t = variables(m, N, d, K, w_Bound, b_Bound)
    for (i, k), var in W.items():
        var.lb = var.ub = W_fix[i, k]

    objective(m, t)
    preactivation(m, X, W, p, q)
    pq_bigM(m, p, q, z, _big_M(X, w_Bound, b_Bound))
    output_fit(m, [gp.quicksum(v_fix[k] * p[n, k] for k in range(K)) for n in range(N)], y)
    indicator(m, W, t, w_Bound, b_Bound)

    _optimize(m, timeout_seconds)
    _, UB, _, status = _bounds_and_status(m)
    feasible = m.SolCount > 0
    m.dispose()
    return dict(feasible=feasible, status=status, nnz=int(UB) if feasible else None)


# ══ Shared machinery ═════════════════════════════════════════════════════════

# ── instance ─────────────────────────────────────────────────────────────────

def _load(id, info=None):
    """X, y, K, w_Bound, b_Bound, v_Bound of instance `id`.
        benchmark found an exact fit   benchmark bounds, K = K_bm
        otherwise                      theoretical bounds (theory_bounds.py), K = N
    (the warm start exists only in the first case: warm_start_sol.py).
    Which one was used, K and the bounds go to info."""
    from instances import get
    inst = get(id)
    if inst.benchmark and inst.benchmark["feasible"]:
        source = "benchmark"
        K, w_Bound, b_Bound, v_Bound = max(inst.K_bm, 1), inst.w_Bound, inst.b_Bound, inst.v_Bound
    else:
        from theory_bounds import theoretical_bounds
        source = "theory"
        th = inst.theory or theoretical_bounds(inst.X, inst.y)
        K, w_Bound, b_Bound, v_Bound = th["K"], th["w_Bound"], th["b_Bound"], th["v_Bound"]
    if info is not None:
        info.update(bounds=source, K=K, w_Bound=w_Bound, b_Bound=b_Bound, v_Bound=v_Bound)
    return inst.X, np.asarray(inst.y, dtype=float).ravel(), K, w_Bound, b_Bound, v_Bound


# ── variables and names ──────────────────────────────────────────────────────

def _nm(base, *idx):
    return f"{base}[{','.join(str(j + 1) for j in idx)}]"


def _nm_ik(base, i, k):
    return f"{base}[{i},{k + 1}]"


def _vars2(m, I, J, base, **kw):
    return {(a, b): m.addVar(name=_nm(base, a, b), **kw) for a in range(I) for b in range(J)}


def _vars1(m, I, base, **kw):
    return {a: m.addVar(name=_nm(base, a), **kw) for a in range(I)}


def _weight_vars(m, d, K, base, B_w, B_b):
    Y = {}
    for i in range(d + 1):
        for k in range(K):
            B = B_b if i == 0 else B_w
            Y[i, k] = m.addVar(lb=-B, ub=B, name=_nm_ik(base, i, k))
    return Y


def _big_M(X, w_Bound, b_Bound):
    return np.sum(w_Bound * np.abs(X), axis=1) + b_Bound


# ── model and solve ──────────────────────────────────────────────────────────

_ENV = None


def _env():
    """One Gurobi environment (one license check-out) shared by all models."""
    global _ENV
    if _ENV is None:
        _ENV = gp.Env()
    return _ENV


def _new_model(threads=None, nonconvex=False, log_file=None):
    m = gp.Model(env=_env())
    if log_file is not None:
        m.setParam('LogFile', log_file)
        m.setParam('LogToConsole', 0)
    if threads is not None:
        m.setParam('Threads', threads)
    m.setParam('NodefileStart', 4)
    if nonconvex:
        m.setParam('NonConvex', 2)
    return m


def _remaining(deadline):
    return None if deadline is None else deadline - time.time()


def _optimize(m, timeout_seconds, deadline=None, cutoff=None):
    rem = _remaining(deadline)
    m.setParam('TimeLimit', timeout_seconds if rem is None else max(min(timeout_seconds, rem), 1.0))
    if cutoff is not None and np.isfinite(cutoff):
        m.setParam('Cutoff', cutoff)
    m.optimize()


_STATUS = {GRB.OPTIMAL: "Optimal", GRB.TIME_LIMIT: "TimeLimit",
           GRB.INFEASIBLE: "Infeasible", GRB.INF_OR_UNBD: "Infeasible",
           GRB.CUTOFF: "Cutoff"}


def _bounds_and_status(m):
    sol = m.SolCount > 0
    UB = float(m.ObjVal) if sol and np.isfinite(m.ObjVal) else float('inf')
    try:
        LB = float(m.ObjBound) if np.isfinite(m.ObjBound) else None
    except Exception:
        LB = None
    return sol, UB, LB, _STATUS.get(m.status, f"GurobiStatus{m.status}")


# ── results ──────────────────────────────────────────────────────────────────

def _extract_W(W, d, K):
    return np.array([[W[i, k].X for k in range(K)] for i in range(d + 1)])


def _extract_t(t, d, K):
    return np.array([[int(round(t[i, k].X)) for k in range(K)] for i in range(d + 1)])


def _solution(m, W, t, d, K):
    if m.SolCount == 0:
        return None, {}
    return _extract_W(W, d, K), dict(t=_extract_t(t, d, K))


def _vprime_to_v(vp, K):
    return np.array([2 * round(vp[k].X) - 1 for k in range(K)], dtype=float)


def _finish(m, W_out, v_out, info=None, **extra):
    _, UB, LB, status = _bounds_and_status(m)
    nodes, runtime = int(m.NodeCount), float(m.Runtime)
    if info is not None:
        info.update(extra)
        info.update(status=status, obj=UB, bound=LB, nodes=nodes, runtime=runtime,
                    num_vars=m.NumVars, num_bin=m.NumBinVars, num_int=m.NumIntVars,
                    num_constrs=m.NumConstrs, num_qconstrs=m.NumQConstrs)
    m.dispose()
    return W_out, v_out, UB, status, nodes, runtime, LB


def _k_range(K, y):
    """k' in {1..K-1}, plus 0 if y >= 0 and K if y <= 0."""
    ks = list(range(1, K))
    if np.all(y >= 0):
        ks = [0] + ks
    if np.all(y <= 0):
        ks = ks + [K]
    return ks


# ── warm start ───────────────────────────────────────────────────────────────

def _use_start(m, sol, vars_, info=None, timeout_seconds=60):
    """Check the warm start `sol` (warm_start_sol.py) in Gurobi: a copy of the model with
    every variable in vars_ fixed to its start value must be feasible.  If it is, set it as
    the start solution and return its objective; otherwise return None.
    vars_: {name in sol: dict of Gurobi variables, keyed like the arrays in sol}."""
    if sol is None:
        return None
    m.update()
    pairs = [(var, float(sol[name][key])) for name, vs in vars_.items()
             for key, var in vs.items()]
    c = m.copy()
    c_vars = c.getVars()
    for var, val in pairs:
        c_vars[var.index].lb = c_vars[var.index].ub = val
    c.setParam("LogFile", m.Params.LogFile)          # the check goes into the model's log
    c.setParam("LogToConsole", m.Params.LogToConsole)
    c.setParam("TimeLimit", timeout_seconds)
    c.optimize()
    ok = c.SolCount > 0
    c.dispose()
    if info is not None:
        info["warm_start_check"] = "feasible" if ok else "infeasible"
    if not ok:
        print("warm start is infeasible in Gurobi: solving without it")
        return None
    for var, val in pairs:
        var.Start = val
    return sol["obj"]


def _network_feasible(X, y, sol, w_Bound, b_Bound, threads=None, info=None, log_file=None):
    """Gurobi check of the warm-start network in the base constraints (check_feasible), for
    when it is used only as an upper bound.  Logged to <log_file>_check.log."""
    log = f"{os.path.splitext(log_file)[0]}_check.log" if log_file else None
    ok = check_feasible(X, y, sol["W"], sol["v"], w_Bound, b_Bound, threads=threads,
                        log_file=log)["feasible"]
    if info is not None:
        info["warm_start_check"] = "feasible" if ok else "infeasible"
    if not ok:
        print("warm start is infeasible in Gurobi: not used as upper bound")
    return ok


# ── solution statistics ──────────────────────────────────────────────────────

def decision(W, v, X):
    """f(x) = sum_k v_k relu(b_k + w_k . x).  W: (d+1, K) with row 0 = bias, v: (K,)."""
    return np.maximum(W[0] + X @ W[1:], 0.0) @ np.asarray(v, dtype=float)


def mse(W, v, X, y):
    return float(np.mean((decision(W, v, X) - np.asarray(y, dtype=float)) ** 2))


def count_weights(W, eps=EPS):
    return int(np.sum(np.abs(W) > eps))


def count_neurons(W, eps=EPS):
    return int(np.sum(np.any(np.abs(W) > eps, axis=0)))
