"""Problem instances by id.

    1. data       X (inputs.py), y (teacher_relu.py)
    1b. theory    theoretical_bounds(X, y) -> guaranteed-feasible bounds (theory_bounds.py)
    2. benchmark  benchmark(id) -> feasible, p, W, v, bounds, K_bm
                  feasible -> W, v is the warm start
    3. MIP        MILP3(id, timeout_seconds)   (formulation.py)

    build()   steps 1-2        get(id)   the Instance        table()   print the index

The id is only a label: stored data belongs to the recipe, through its name (e.g.
N10_d2_lhs0_dense_t0).  Renumber or reorder INSTANCES at any time; every id then shows the
data of its recipe.  A recipe taken out of INSTANCES keeps its stored data.
instances.json holds everything; instances.csv is the index (one row per id, also not yet
built ones), rewritten by build() and table().
New column: add a field with a default to Instance, fill it, add it to row().

Usage:
    from instances import build, get, table
    from formulation import MILP3
    build()
    table()
    inst = get(1);  inst.X, inst.benchmark["W"], inst.w_Bound
    W, v, obj, status, nodes, runtime, LB = MILP3(1, timeout_seconds=600)
"""
import csv
import json
import os
from dataclasses import dataclass, fields

import numpy as np

from inputs import make_X
from teacher_relu import dense_teacher, sparse_teacher

HERE = os.path.dirname(os.path.abspath(__file__))
STORE = os.path.join(HERE, "instances.json")
INDEX = os.path.join(HERE, "instances.csv")

GENERATORS = {"dense": dense_teacher, "sparse": sparse_teacher}

# ── instance recipes ─────────────────────────────────────────────────────────
#   X = make_X(X_method, N, d, X_seed),  y = teacher `generator` with `teacher_seed`

def _r(N, d, generator, X_seed, teacher_seed=0, X_method="lhs"):
    return dict(N=N, d=d, X_method=X_method, X_seed=X_seed, generator=generator,
                teacher_seed=teacher_seed)


def name(r):
    """The recipe's name, under which its data is stored."""
    return (f"N{r['N']}_d{r['d']}_{r['X_method']}{r['X_seed']}_{r['generator']}"
            f"_t{r['teacher_seed']}")


#   id: _r(N, d, generator, X_seed)          (teacher_seed = 0, X_method = "lhs")
INSTANCES = {
     1: _r( 5, 2, "dense",  0),  2: _r( 5, 2, "dense",  1),  3: _r( 5, 2, "dense",  2),
     4: _r( 5, 2, "sparse", 0),  5: _r( 5, 2, "sparse", 1),  6: _r( 5, 2, "sparse", 2),
     7: _r( 5, 3, "dense",  0),  8: _r( 5, 3, "dense",  1),  9: _r( 5, 3, "dense",  2),
    10: _r( 5, 3, "sparse", 0), 11: _r( 5, 3, "sparse", 1), 12: _r( 5, 3, "sparse", 2),
    13: _r( 7, 2, "dense",  0), 14: _r( 7, 2, "dense",  1), 15: _r( 7, 2, "dense",  2),
    16: _r( 7, 2, "sparse", 0), 17: _r( 7, 2, "sparse", 1), 18: _r( 7, 2, "sparse", 2),
    19: _r( 7, 3, "dense",  0), 20: _r( 7, 3, "dense",  1), 21: _r( 7, 3, "dense",  2),
    22: _r( 7, 3, "sparse", 0), 23: _r( 7, 3, "sparse", 1), 24: _r( 7, 3, "sparse", 2),
    25: _r(10, 2, "dense",  0), 26: _r(10, 2, "dense",  1), 27: _r(10, 2, "dense",  2),
    28: _r(10, 2, "sparse", 0), 29: _r(10, 2, "sparse", 1), 30: _r(10, 2, "sparse", 2),
    31: _r(10, 3, "dense",  0), 32: _r(10, 3, "dense",  1), 33: _r(10, 3, "dense",  2),
    34: _r(10, 3, "sparse", 0), 35: _r(10, 3, "sparse", 1), 36: _r(10, 3, "sparse", 2),
    37: _r(10, 5, "dense",  0), 38: _r(10, 5, "dense",  1), 39: _r(10, 5, "dense",  2),
    40: _r(10, 5, "sparse", 0), 41: _r(10, 5, "sparse", 1), 42: _r(10, 5, "sparse", 2),
    43: _r(20, 2, "dense",  0), 44: _r(20, 2, "dense",  1), 45: _r(20, 2, "dense",  2),
    46: _r(20, 2, "sparse", 0), 47: _r(20, 2, "sparse", 1), 48: _r(20, 2, "sparse", 2),
    49: _r(20, 3, "dense",  0), 50: _r(20, 3, "dense",  1), 51: _r(20, 3, "dense",  2),
    52: _r(20, 3, "sparse", 0), 53: _r(20, 3, "sparse", 1), 54: _r(20, 3, "sparse", 2),
    55: _r(20, 5, "dense",  0), 56: _r(20, 5, "dense",  1), 57: _r(20, 5, "dense",  2),
    58: _r(20, 5, "sparse", 0), 59: _r(20, 5, "sparse", 1), 60: _r(20, 5, "sparse", 2),
}
_dup = [n for n in {name(r) for r in INSTANCES.values()}
        if sum(name(r) == n for r in INSTANCES.values()) > 1]
assert not _dup, f"the same recipe has two ids: {_dup}"

# ── data type ────────────────────────────────────────────────────────────────

@dataclass
class Instance:
    # recipe
    id: int                       # current id (from INSTANCES; not stored)
    name: str
    generator: str
    N: int
    d: int
    teacher_seed: int
    # 1. data
    X: np.ndarray                 # (N, d)
    y: np.ndarray                 # (N,)
    X_method: str = None
    X_seed: int = None
    teacher: dict = None          # W (d+1, K) row 0 = bias, v, K, nnz, neurons
    # 2. benchmark
    benchmark: dict = None        # feasible, p, W, v, nonzeros, max_residual, epochs, runtime, history
    K_bm: int = None              # active neurons of the benchmark network
    w_Bound: float = None
    b_Bound: float = None
    v_Bound: float = None
    # theoretical bounds (theory_bounds.py)
    theory: dict = None           # R, L, Delta, N, w_Bound, b_Bound, v_Bound, K, M_max, ...

    @property
    def start(self):
        """Warm start (W, v): the benchmark network if feasible, else None."""
        b = self.benchmark
        return (b["W"], b["v"]) if b and b["feasible"] else None

    def row(self):
        """The columns of the index file instances.csv."""
        t, b, th = self.teacher or {}, self.benchmark or {}, self.theory or {}
        return dict(
            id=self.id, name=self.name, N=self.N, d=self.d, X_method=self.X_method, X_seed=self.X_seed,
            generator=self.generator, teacher_seed=self.teacher_seed,
            teacher_K=t.get("K"), teacher_nnz=t.get("nnz"), teacher_neurons=t.get("neurons"),
            feasible=b.get("feasible"), p=b.get("p"), bm_nnz=b.get("nonzeros"), K_bm=self.K_bm,
            w_Bound=self.w_Bound, b_Bound=self.b_Bound, v_Bound=self.v_Bound,
            bm_residual=b.get("max_residual"), bm_epochs=b.get("epochs"),
            bm_runtime=b.get("runtime"),
            th_w_Bound=th.get("w_Bound"), th_b_Bound=th.get("b_Bound"),
            th_v_Bound=th.get("v_Bound"), th_K=th.get("K"), th_M_max=th.get("M_max"),
            th_R=th.get("R"), th_L=th.get("L"), th_Delta=th.get("Delta"),
        )

    def to_dict(self):
        return {f.name: _jsonable(getattr(self, f.name)) for f in fields(self) if f.name != "id"}

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        inst = cls(**{"id": None, **{k: v for k, v in d.items() if k in names}})
        inst.X, inst.y = np.array(inst.X), np.array(inst.y)
        for part in (inst.teacher, inst.benchmark):
            if part:
                part["W"], part["v"] = np.array(part["W"]), np.array(part["v"])
        return inst


# ── steps 1-2 ────────────────────────────────────────────────────────────────

def build(ids=None, overwrite=False, verbose=True):
    """Steps 1-2 for `ids` (default: all); already benchmarked ones are skipped."""
    from benchmark import benchmark
    from theory_bounds import theoretical_bounds

    for id in (INSTANCES if ids is None else ids):
        store = _read()
        if id in store and store[id].benchmark is not None and not overwrite:
            continue
        r = INSTANCES[id]

        # 1. data
        X = make_X(r["X_method"], r["N"], r["d"], seed=r["X_seed"])
        y, teacher = GENERATORS[r["generator"]](X, seed=r["teacher_seed"])
        store[id] = Instance(
            id=id, name=name(r), **r, X=X, y=y,
            teacher=dict(W=teacher["W"], v=teacher["v"], K=teacher["W"].shape[1],
                         nnz=teacher["nnz"], neurons=teacher["neurons"]),
            theory=theoretical_bounds(X, y))
        _write(store)

        # 2. benchmark
        if verbose:
            print(f"id {id} ({name(r)}): benchmark")
        save_benchmark(id, benchmark(id, verbose=verbose))


def save_benchmark(id, result):
    """Store the dict returned by benchmark(id) in instance `id`."""
    store = _read()
    inst = store[id]
    inst.benchmark = {k: result[k] for k in ("feasible", "p", "W", "v", "nonzeros",
                                             "max_residual", "epochs", "runtime", "history")}
    inst.K_bm, inst.w_Bound, inst.b_Bound, inst.v_Bound = (
        result["K_bm"], result["w_Bound"], result["b_Bound"], result["v_Bound"])
    _write(store)


# ── access ───────────────────────────────────────────────────────────────────

def get(id):
    """The stored Instance `id`."""
    if id not in INSTANCES:
        raise KeyError(f"no instance {id} in INSTANCES")
    store = _read()
    if id not in store:
        raise KeyError(f"instance {id} ({name(INSTANCES[id])}) is not built yet: "
                       f"run build([{id}])")
    return store[id]


def table():
    """Print the index (all ids, built or not) and rewrite instances.csv."""
    _write_index()
    store = _read()
    for id, r in INSTANCES.items():
        if id not in store:
            print(f"id {id:>3}: {name(r):24s} not built")
            continue
        r = store[id].row()
        print(f"id {id:>3}: {r['name']:24s} teacher nnz={r['teacher_nnz']!s:<5} "
              f"feasible={r['feasible']!s:<5} p={_fmt(r['p']):<7} bm nnz={r['bm_nnz']!s:<5} "
              f"K_bm={r['K_bm']!s:<4} w_Bound={_fmt(r['w_Bound'])} b_Bound={_fmt(r['b_Bound'])}")


def _fmt(x):
    return "-" if x is None else f"{x:.3g}"


# ── storage ──────────────────────────────────────────────────────────────────

def _read():
    """{id: Instance} for the built instances of INSTANCES (data looked up by name)."""
    raw = _raw()
    store = {}
    for id, r in INSTANCES.items():
        if name(r) in raw:
            store[id] = Instance.from_dict(raw[name(r)])
            store[id].id = id
    return store


def _raw():
    if not os.path.exists(STORE):
        return {}
    with open(STORE) as f:
        return json.load(f)


def _write(store):
    """Save the instances of `store` under their names; other stored recipes are kept."""
    raw = _raw()
    for inst in store.values():
        raw[inst.name] = inst.to_dict()
    tmp = STORE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(dict(sorted(raw.items())), f)
    os.replace(tmp, STORE)
    _write_index()


def _write_index():
    """instances.csv: one row per id of INSTANCES, in id order."""
    store = _read()
    rows = [store[id].row() if id in store else dict(id=id, name=name(r), **r)
            for id, r in sorted(INSTANCES.items())]
    columns = list(Instance(id=None, name=None, generator=None, N=None, d=None,
                            teacher_seed=None, X=None, y=None).row())
    with open(INDEX, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


if __name__ == "__main__":
    build()
    table()
