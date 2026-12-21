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
| [`figures/`](figures/) | Figures 2–4 of the paper, as built by `make_figures.py` (PNG and EPS). |
| [`tables/table1.md`](tables/table1.md) | Table 1 of the paper (HTML and LaTeX), as built by `make_table.py`. |
| [`reproduce_figures.ipynb`](reproduce_figures.ipynb) | Notebook that rebuilds Table 1 and Figures 2–4 from the recorded runs and checks the numbers against the paper. |
| [`classification/formulation.py`](classification/formulation.py) | The MIP formulations MINLP1, MILP1 and MILP6 (Gurobi). |
| [`classification/milp_classification.py`](classification/milp_classification.py) | Solves one sample with one formulation. |
| [`classification/train_classification.py`](classification/train_classification.py) | Trains one sample with gradient descent; also loads and samples the data for both. See [`ALGORITHM.md`](classification/ALGORITHM.md). |
| [`classification/run_compare.py`](classification/run_compare.py) | Runs every method on every sample, in parallel. |
| [`classification/make_table.py`](classification/make_table.py), [`make_figures.py`](classification/make_figures.py) | Build Table 1 and Figures 2–4 from the recorded runs (with [`plot_scatter.py`](classification/plot_scatter.py) and [`plot_profiles.py`](classification/plot_profiles.py)). |
| [`classification/data/`](classification/data/) | The 20 UCI data files; [`ABOUT.md`](classification/data/ABOUT.md) gives their sources and preprocessing. |
| [`classification/results/CPAIOR/`](classification/results/) | The recorded runs: one JSON and one log per run, and a table per run block. |
| [`classification/CPAIOR_RUNS.md`](classification/CPAIOR_RUNS.md) | Every setting of the runs, and how to regenerate them. |

## Names in the paper and in the code

| Paper | Code |
|---|---|
| MINLP (Fischetti and Jo) | `MINLP1` |
| MILP | `MILP1` |
| eMILP | `MILP6`: sign enumeration over k′, lexicographic symmetry breaking, the active-neuron constraint z ≤ Σ t, nonempty-neuron constraints, and a time limit per k′ subproblem |
| GD (plain) | `train_classification.py --plain` |
| GD, p = 1, 0.7, 0.4, 0.1 | `train_classification.py --p <p>` (reweighted ℓ1 / ℓp penalty on the path weights) |

## The runs behind the paper

Every run has N = 10 training points, K = 5 or K = 10 hidden neurons, 900 seconds of CPU time
and 1 thread. There are 115 samples per K: 23 datasets with 5 seeds each.

| Run | Methods | Settings |
|---|---|---|
| THURSDAY | MINLP, MILP | Exact fit. Path weights \|v_k w_kj\| ≤ 10 and path biases \|v_k b_k\| ≤ 1. If no network is found, up to 3 retries with every bound multiplied by 10, within the same budget. |
| SATURDAY | eMILP | Exact fit. \|v_k w_kj\| ≤ 10 and \|v_k b_k\| ≤ 100, with no retries. The 900 s are split among the k′ subproblems as given in [`CPAIOR_RUNS.md`](classification/CPAIOR_RUNS.md#3-mip-settings-thursday-and-saturday). |
| FRIDAY | GD (plain and p = 1, 0.7, 0.4, 0.1) | Adam, learning rate 0.01, λ = 0.005 (0 for plain). The best iterate is checked every 100 epochs. A run stops at epoch ≥ max(3 e_best, e_best + 30 000), at the CPU budget, or after 10⁷ epochs. |

## Rebuilding the table and figures

1. Install the software (`gurobipy` needs a Gurobi license only to solve MIPs; rebuilding the
   table and figures does not need one):
   ```
   pip install -r requirements.txt
   ```
2. From the repository root:
   ```
   python classification/make_table.py      # tables/table1.md
   python classification/make_figures.py    # figures/fig2_*, fig3_*, fig4_* (.png, .eps)
   ```
   With the versions in `requirements.txt`, the PNG files are byte-identical to the ones in the
   paper. Or run the notebook, which calls both and checks the numbers against the paper:
   ```
   jupyter nbconvert --to notebook --execute reproduce_figures.ipynb --output reproduce_figures.ipynb
   ```

## Rerunning the experiments

From the repository root. Each command can be resumed: runs that already have a result are
skipped. Together they take several hundred CPU hours; the recorded runs used 12 parallel jobs.

```
python classification/run_compare.py --K 5  --formulations MINLP1 MILP1 --ps --no_plain --w_bound 10 --b_bound 1 --retries 3 --tag THURSDAY --jobs 12 --out_dir classification/results/CPAIOR/THURSDAY/compare_THURSDAY_N10_K5
python classification/run_compare.py --K 10 --formulations MINLP1 MILP1 --ps --no_plain --w_bound 10 --b_bound 1 --retries 3 --tag THURSDAY --jobs 12 --out_dir classification/results/CPAIOR/THURSDAY/compare_THURSDAY_N10_K10
python classification/run_compare.py --K 5  --formulations MILP6 --ps --no_plain --w_bound 10 --b_bound 100 --retries 0 --tag SATURDAY --jobs 12 --out_dir classification/results/CPAIOR/SATURDAY/compare_SATURDAY_N10_K5
python classification/run_compare.py --K 10 --formulations MILP6 --ps --no_plain --w_bound 10 --b_bound 100 --retries 0 --tag SATURDAY --jobs 12 --out_dir classification/results/CPAIOR/SATURDAY/compare_SATURDAY_N10_K10
python classification/run_compare.py --K 5  --no_milp --ps 1 0.7 0.4 0.1 --tag FRIDAY --jobs 12 --out_dir classification/results/CPAIOR/FRIDAY/compare_FRIDAY_N10_K5
python classification/run_compare.py --K 10 --no_milp --ps 1 0.7 0.4 0.1 --tag FRIDAY --jobs 12 --out_dir classification/results/CPAIOR/FRIDAY/compare_FRIDAY_N10_K10
```

To rerun into the recorded folders, move the recorded results away first (existing runs are
skipped). Most recorded FRIDAY runs are copies of identical earlier runs; see section 4 of
[`CPAIOR_RUNS.md`](classification/CPAIOR_RUNS.md).

**What reproduces exactly:** the training samples, the optimal MIP objectives and networks, and
the GD runs ended by the stopping rule. 76 such runs of every method were rerun with this code
and matched the recorded results (section 6 of `CPAIOR_RUNS.md`).

**What can differ on another machine:** CPU times, and the results of runs stopped by the
900-second budget (MIP runs that reach the time limit and GD runs that end on the budget), since
how far a run gets in 900 CPU seconds depends on the machine and the solver version.

## Software used for the recorded runs

| Item | Version |
|---|---|
| Python | 3.14.6 (Anaconda, 64-bit) |
| Gurobi (`gurobipy`) | 14.0.0 |
| PyTorch | 2.15.0 (CPU) |
| NumPy | 2.5.4 |
| scikit-learn | 1.9.0 (for the moons, circles and blobs datasets) |
| matplotlib | 3.11.2 (figures) |
| OS / CPU | Windows 11, Intel Core Ultra 7 165H |
