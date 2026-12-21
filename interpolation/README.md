# Interpolation

This folder solves the same problem for regression. It looks for the sparsest one-hidden-layer
ReLU network that fits real-valued targets exactly. The paper's experiments use the
classification code in [`../classification/`](../classification/), not this folder.

The targets come from a random "teacher" ReLU network evaluated at inputs spread over
[−1, 1]^d. A dense teacher has K = ⌈N/2⌉ neurons with about 90 % of its weights nonzero. A
sparse teacher has K = 5N neurons with about 10 % nonzero.

| File | What it does |
|---|---|
| `inputs.py` | Inputs X: Latin hypercube (default), Sobol, uniform or sphere |
| `teacher_relu.py` | Targets y from a dense or sparse random teacher network |
| `theory_bounds.py` | Weight and bias bounds that guarantee an exact interpolant exists |
| `benchmark.py` | Sparsified gradient descent (reweighted ℓ1 / ℓp). Its network gives the MIP its K, its bounds and a warm start |
| `instances.py` | The 60 instances (N = 5, 7, 10, 20; d = 2, 3, 5; dense or sparse teacher; 3 seeds each), stored in `instances.json` and listed in `instances.csv` |
| `formulation.py` | The formulations `MINLP1`, `MINLP2`, `MILP1`–`MILP4` and `MILP_customize` |
| `warm_start_sol.py` | The benchmark network written in each formulation's variables |
| `run.py` | One MIP run. The result is added to `results.json`, and Gurobi logs go to `result/` |
| `results.py` | Reads and prints `results.json` |
| `check_repro.py` | Rebuilds an instance and checks that everything comes out identical |

The instances are already built in `instances.json`. To rebuild them, and to solve one:

```
cd interpolation
python instances.py                       # build any missing instances and print the index
python run.py --Model 6 --id 1 --hours 1  # MILP4 on instance 1, 1 hour
python check_repro.py 1                   # data, bounds and benchmark reproduce exactly
```

`--Model` takes 1 MINLP1, 2 MINLP2, 3 MILP1, 4 MILP2, 5 MILP3, 6 MILP4 or 7 MILP_customize.
