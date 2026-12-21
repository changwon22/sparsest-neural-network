"""Reproducibility check for one instance: everything must come out identical again.

    python check_repro.py 1                              # data, theory bounds, benchmark
    python check_repro.py 1 --Model 5 --hours 0.05 --threads 1   # + the MIP, run twice

1. data            regenerate X, y, teacher from the recipe; compare with the stored ones
2. theory bounds   recompute; compare with the stored ones
3. benchmark       rerun benchmark(id); compare W, v, p and every training run's residual
4. MIP (--Model)   run the model twice; compare status, obj, LB, nodes, W, v
                   (reproducible only if both runs finish before the time limit; logs go to
                   result/<instance name>/<model>/repro/)
The stored instance is not changed.  If it is not built yet, it is built first.
"""
import argparse
import os

import numpy as np

import formulation as F
from benchmark import benchmark
from inputs import make_X
from instances import GENERATORS, INSTANCES, _read, build, get, name as recipe_name
from run import MODELS
from theory_bounds import theoretical_bounds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("id", type=int)
    ap.add_argument("--Model", type=int, choices=sorted(MODELS))
    ap.add_argument("--hours", type=float, default=0.05)
    ap.add_argument("--threads", type=int)
    a = ap.parse_args()

    store = _read()
    if a.id not in store or store[a.id].benchmark is None:
        print(f"instance {a.id} is not built yet: building it first")
        build([a.id])
    inst, r = get(a.id), INSTANCES[a.id]
    ok = []

    print("1. data")
    X = make_X(r["X_method"], r["N"], r["d"], seed=r["X_seed"])
    y, teacher = GENERATORS[r["generator"]](X, seed=r["teacher_seed"])
    ok += [_same("X", X, inst.X), _same("y", y, inst.y),
           _same("teacher W", teacher["W"], inst.teacher["W"]),
           _same("teacher v", teacher["v"], inst.teacher["v"])]

    print("2. theory bounds")
    th = theoretical_bounds(X, y)
    ok += [_same(k, th[k], inst.theory[k]) for k in ("w_Bound", "b_Bound", "K", "M_max")]

    print("3. benchmark (rerun, this takes as long as the original)")
    bm, old = benchmark(a.id, verbose=False), inst.benchmark
    ok += [_same("feasible", bm["feasible"], old["feasible"]), _same("p", bm["p"], old["p"]),
           _same("W", bm["W"], old["W"]), _same("v", bm["v"], old["v"]),
           _same("residual of every training run", [s["max_residual"] for s in bm["history"]],
                 [s["max_residual"] for s in old["history"]])]

    if a.Model:
        name = MODELS[a.Model]
        model = getattr(F, name)
        out = os.path.join("result", recipe_name(r), name, "repro")
        os.makedirs(out, exist_ok=True)
        print(f"4. {name} twice ({a.hours} h each, threads={a.threads})")
        res = []
        for run in (1, 2):
            info = {}
            W, v, obj, status, nodes, runtime, LB = model(
                a.id, a.hours * 3600, True, threads=a.threads,
                log_file=os.path.join(out, f"run{run}.log"), info=info)
            print(f"   run {run}: status={status} obj={obj} LB={LB} nodes={nodes} "
                  f"time={runtime:.1f}s")
            res.append(dict(status=status, obj=obj, LB=LB, nodes=nodes, W=W, v=v))
        if any(x["status"] == "TimeLimit" for x in res):
            print("   a run hit the time limit: the two runs need not match "
                  "(use a smaller instance or more time)")
        for k in ("status", "obj", "LB", "nodes", "W", "v"):
            ok.append(_same(k, res[0][k], res[1][k]))

    print("\nALL IDENTICAL" if all(ok) else "\nSOME RESULTS DIFFER (see above)")


def _same(label, a, b):
    """Print whether a and b are identical (exactly, also for arrays)."""
    if a is None or b is None or isinstance(a, (str, bool)):
        same = a == b
        diff = "" if same else f"  ({a} vs {b})"
    else:
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        same = a.shape == b.shape and np.array_equal(a, b)
        diff = "" if same else (f"  (shapes {a.shape} vs {b.shape})" if a.shape != b.shape
                                else f"  (max difference {np.max(np.abs(a - b)):.2e})")
    print(f"   {label:32s} {'identical' if same else 'DIFFERENT'}{diff}")
    return bool(same)


if __name__ == "__main__":
    main()
