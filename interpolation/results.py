"""MIP results: one record per run in results.json (every run is kept, also reruns).

Records are tied to the instance's recipe name; load() gives each the instance's current id
(None if the recipe is no longer in INSTANCES), so renumbering ids is safe.
A record holds the summary (COLUMNS), the network found (W: d x K input weights, b: K
biases, v: K output signs) and, for MILP2-4, one entry per k' subproblem.  The Gurobi logs
of a run are in its result_dir.  Infinite / NaN values are stored as null.

Usage:
    from results import load, table
    rows = load()                  # list of dicts
    table()
"""
import json
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STORE = os.path.join(HERE, "results.json")

COLUMNS = ["id", "instance", "model", "k_prime", "bounds", "status", "obj", "LB", "gap", "time", "nodes", "K",
           "n_neurons", "mse", "w_Bound", "b_Bound", "warm_start",
           "warm_start_check", "warm_start_obj", "bm_nnz", "teacher_nnz", "hours", "threads",
           "result_dir", "date"]
DETAILS = ["best_k_prime", "num_vars", "num_bin", "num_constrs", "W", "b", "v", "subproblems"]


def save(row):
    """Append the record of one run."""
    row = _jsonable({c: row.get(c) for c in COLUMNS + DETAILS})
    row["date"] = row["date"] or time.strftime("%Y-%m-%d %H:%M:%S")
    rows = load() + [row]
    tmp = STORE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rows, f, indent=1, allow_nan=False)
    os.replace(tmp, STORE)


def load():
    """All records, each with the current id of its instance."""
    from instances import INSTANCES, name
    if not os.path.exists(STORE):
        return []
    with open(STORE) as f:
        rows = json.load(f)
    ids = {name(r): id for id, r in INSTANCES.items()}
    for r in rows:
        r["id"] = ids.get(r["instance"])
    return sorted(rows, key=lambda r: (r["id"] is None, r["id"] or 0, r["model"],
                                       -1 if r["k_prime"] is None else r["k_prime"], r["date"]))


def table():
    for r in load():
        kp = "" if r["k_prime"] is None else f" k'={r['k_prime']}"
        print(f"id {r['id']!s:>4} {r['instance']:24s} {r['model'] + kp:16s} {r.get('bounds')!s:9s} {r['status']:10s} "
              f"obj={r['obj']!s:<6} "
              f"LB={r['LB']!s:<6} gap={_fmt(r['gap'])}%  time={_fmt(r['time'])}s  "
              f"neurons={r['n_neurons']!s:<4} bm nnz={r['bm_nnz']!s:<4} "
              f"teacher nnz={r['teacher_nnz']}")


def _fmt(x):
    return "-" if x is None else f"{x:.3g}"


def _jsonable(x):
    """numpy -> plain Python; inf / NaN -> None (valid JSON, readable in a browser)."""
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x
