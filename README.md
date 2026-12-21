# sparsest-neural-network

Code and results for the paper **"What is the sparsest neural network that fits the data?"**
by Changwon Lee, Jeff Linderoth and Thiago Serra.

The paper asks for the single-hidden-layer ReLU network with the fewest nonzero weights and
biases that fits a training sample exactly. It compares mixed-integer formulations of this
problem with gradient descent (plain and sparsified) on binary classification samples from 23
datasets.

## Contents

| Folder / file | What it is |
|---|---|
| [`classification/`](classification/) | The code behind every experiment in the paper: the MIP formulations, the gradient-descent baselines, the run drivers, and the scripts that build the table and figures. The 20 UCI data files are in [`classification/data/`](classification/data/). |
| [`interpolation/`](interpolation/) | The same problem for regression: an exact fit of real-valued targets made by a random "teacher" network. It is a companion code base and is not used for the paper's results. See [`interpolation/README.md`](interpolation/README.md). |
| [`figures/`](figures/) | The figures of the paper. See [`figures/README.md`](figures/README.md). |
| [`reproduce_figures.ipynb`](reproduce_figures.ipynb) | Notebook that rebuilds Table 1 and Figures 2–4 from the recorded runs and checks the numbers against the paper. |

## Names in the paper and in the code

| Paper | Code |
|---|---|
| MINLP (Fischetti and Jo) | `MINLP1` |
| MILP | `MILP1` |
| eMILP | `MILP6`: sign enumeration over k′, lexicographic symmetry breaking, the active-neuron constraint z ≤ Σ t, nonempty-neuron constraints, and a time limit per k′ subproblem |
| GD (plain) | `train_classification.py --plain` |
| GD, p = 1, 0.7, 0.4, 0.1 | `train_classification.py --p <p>` (reweighted ℓ1 / ℓp penalty on the path weights) |

[`classification/ALGORITHM.md`](classification/ALGORITHM.md) describes the gradient method,
and [`classification/CPAIOR_RUNS.md`](classification/CPAIOR_RUNS.md) gives every setting of
the runs.

## The runs behind the paper

Every run has N = 10 training points, K = 5 or K = 10 hidden neurons, 900 seconds of CPU time
and 1 thread. There are 115 samples per K: 23 datasets with 5 seeds each.

| Run | Methods | Settings |
|---|---|---|
| THURSDAY | MINLP, MILP | Exact fit. Path weights \|v_k w_kj\| ≤ 10 and path biases \|v_k b_k\| ≤ 1. If no network is found, up to 3 retries with every bound multiplied by 10, within the same budget. |
| SATURDAY | eMILP | Exact fit. \|v_k w_kj\| ≤ 10 and \|v_k b_k\| ≤ 100, with no retries. |
| FRIDAY | GD (plain and p = 1, 0.7, 0.4, 0.1) | Adam, learning rate 0.01, λ = 0.005 (0 for plain). The best iterate is checked every 100 epochs. A run stops at epoch ≥ max(3 e_best, e_best + 30 000), at the CPU budget, or after 10⁷ epochs. |

THURSDAY also ran `MILP5b` and `MILP6` with its own bounds. Those runs are not in the paper.

## Reproducing the table and figures

1. Install the software:
   ```
   pip install -r requirements.txt
   ```
   `gurobipy` needs a Gurobi license to rerun the MIPs. Rebuilding the figures from the
   recorded runs does not need one.
2. Put the recorded runs in `classification/results/CPAIOR/`, as described in
   [`classification/results/README.md`](classification/results/README.md).
3. Run the notebook from the repository root:
   ```
   jupyter notebook reproduce_figures.ipynb
   ```
   or, without opening it:
   ```
   jupyter nbconvert --to notebook --execute reproduce_figures.ipynb --output reproduce_figures.ipynb
   ```
   The notebook writes the figures to `figures/reproduced/`. It also prints, for each method
   and K, the number of fitted samples, of proven optima and the mean test accuracy, next to
   the values in the paper's Table 1.

The scripts the notebook calls can also be run directly from the repository root:

```
python classification/make_cpaior_table.py v02             # Table 1 (HTML and LaTeX)
python classification/plot_cpaior.py --version v02         # Figures 2 and 3
python classification/plot_accuracy_plaingd_emilp.py       # Figure 4
```

`v02` is the data version used in the paper: eMILP from SATURDAY, MINLP and MILP from
THURSDAY, and GD from FRIDAY.

## Rerunning the experiments

Run these commands from the repository root. Each one can be resumed: runs that already have a
result are skipped. Together they take several hundred CPU hours. The recorded runs used 12
parallel jobs.

```
python classification/run_thursday.py      # MINLP, MILP (and MILP5b, MILP6 with B = 1)
python classification/run_saturday.py      # eMILP with W = 10, B = 100, no retries
python classification/run_compare.py --Ns 10 --K 5  --no_milp --ps 1 0.7 0.4 0.1 --cpu_budget 900 --tag FRIDAY --jobs 12 --out_dir classification/results/CPAIOR/FRIDAY/compare_FRIDAY_N10_K5
python classification/run_compare.py --Ns 10 --K 10 --no_milp --ps 1 0.7 0.4 0.1 --cpu_budget 900 --tag FRIDAY --jobs 12 --out_dir classification/results/CPAIOR/FRIDAY/compare_FRIDAY_N10_K10
```

Use `run_compare.py` for the GD runs rather than `classification/run_friday.py`. The FRIDAY
driver copied the runs that the stopping rule had already ended in two earlier 300-second
experiments, and it needs their result folders, which are not included. Because training is
deterministic, the copies are the same networks a fresh run gives. See section 4 of
[`classification/CPAIOR_RUNS.md`](classification/CPAIOR_RUNS.md).

**What reproduces exactly:** the training samples, the optimal MIP objectives, and the GD runs
ended by the stopping rule.

**What can differ on another machine:** CPU times, and the results of runs stopped by the
900-second budget. These are MIP runs that reach the time limit and GD runs that end on the
budget, since how far a run gets in 900 CPU seconds depends on the machine and the solver
version.

## Software used for the recorded runs

| Item | Version |
|---|---|
| Python | 3.14.6 (Anaconda, 64-bit) |
| Gurobi (`gurobipy`) | 14.0.0 |
| PyTorch | 2.15.0 (CPU) |
| NumPy | 2.5.4 |
| scikit-learn | 1.9.0 (for the moons, circles and blobs datasets) |
| OS / CPU | Windows 11, Intel Core Ultra 7 165H |
