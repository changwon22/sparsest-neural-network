"""One MIP job.

    python run.py --Model 5 --id 1 --hours 1
    python run.py --Model 5 --id 1 --hours 1 --sub_hours 0.2 --no_warm_start
    python run.py --Model 5 --id 1 --hours 1 --k_prime 2 --cutoff 7

Model: 1 MINLP1, 2 MINLP2, 3 MILP1, 4 MILP2, 5 MILP3, 6 MILP4, 7 MILP_customize.
Gurobi logs go to result/<instance name>/<model>/ (.../k<k'>/ for a single k'), named after
the recipe so that renumbering ids (instances.py) cannot mix runs up:
gurobi.log, and for MILP2-4 gurobi_kp<k'>.log per subproblem.  Everything else (summary,
network W, b, v, per-k' subproblems) is one record in results.json.  A rerun appends to the
logs (Gurobi writes a dated header per run) and adds a new record.
"""
import argparse
import os

import formulation as F
import results
from instances import INSTANCES, get, name as recipe_name

MODELS = {1: "MINLP1", 2: "MINLP2", 3: "MILP1", 4: "MILP2", 5: "MILP3", 6: "MILP4",
          7: "MILP_customize"}
SUB_FIELDS = ["k_prime", "status", "obj", "bound", "nodes", "runtime", "cutoff",
              "warm_start_check"]                          # per-k' record (MILP2-4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Model", type=int, required=True, choices=sorted(MODELS))
    ap.add_argument("--id", type=int, required=True)
    ap.add_argument("--hours", type=float, required=True, help="total time limit")
    ap.add_argument("--no_warm_start", action="store_true")
    ap.add_argument("--sub_hours", type=float, help="time limit per k' subproblem (Models 4-7)")
    ap.add_argument("--k_prime", type=int, help="solve only this k' (Models 4-7)")
    ap.add_argument("--cutoff", type=float, help="with --k_prime: best objective known so far")
    ap.add_argument("--threads", type=int)
    a = ap.parse_args()

    name = MODELS[a.Model]
    single = a.Model >= 4 and a.k_prime is not None
    instance = recipe_name(INSTANCES[a.id])
    out = os.path.join("result", instance, name, f"k{a.k_prime}" if single else "")
    os.makedirs(out, exist_ok=True)

    info = {}
    kw = dict(threads=a.threads, log_file=os.path.join(out, "gurobi.log"), info=info)
    if single:
        model = getattr(F, name + "_k")
        kw.update(k_prime=a.k_prime, cutoff=a.cutoff)
    else:
        model = getattr(F, name)
        if a.Model >= 4 and a.sub_hours:
            kw["sub_timeout_seconds"] = a.sub_hours * 3600
    W, v, obj, status, nodes, runtime, LB = model(a.id, a.hours * 3600, not a.no_warm_start, **kw)

    found = W is not None
    inst = get(a.id)
    ws = info.get("warm_start_obj")
    results.save(dict(
        id=a.id, instance=instance, model=name, k_prime=a.k_prime if single else None, bounds=info["bounds"],
        status=status, obj=obj if found else None, LB=LB,
        gap=abs(obj - LB) / obj * 100 if found and LB is not None and obj > 0 else None,
        time=runtime, nodes=nodes, K=info["K"], w_Bound=info["w_Bound"], b_Bound=info["b_Bound"],
        n_neurons=F.count_neurons(W) if found else None,
        mse=F.mse(W, v, inst.X, inst.y) if found else None,
        warm_start=ws is not None, warm_start_check=info.get("warm_start_check"),
        warm_start_obj=ws,
        bm_nnz=inst.benchmark["nonzeros"] if inst.benchmark else None,
        teacher_nnz=inst.teacher["nnz"], hours=a.hours, threads=a.threads, result_dir=out,
        best_k_prime=info.get("k_prime"), num_vars=info.get("num_vars"),
        num_bin=info.get("num_bin"), num_constrs=info.get("num_constrs"),
        W=W[1:] if found else None, b=W[0] if found else None, v=v if found else None,
        subproblems=[{k: sp.get(k) for k in SUB_FIELDS} for sp in info.get("subproblems", [])]
                    or None))
    print(f"{name} id {a.id}: obj={obj}  LB={LB}  status={status}  time={runtime:.1f}s  "
          f"bounds={info['bounds']}  -> {out}")


if __name__ == "__main__":
    main()
