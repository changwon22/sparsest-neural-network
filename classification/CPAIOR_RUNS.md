# The runs behind the paper

This document gives every setting of the three runs whose results are in the paper, and how to
regenerate them. The recorded results are in [`results/CPAIOR/`](results/CPAIOR/) (see
[`results/README.md`](results/README.md)).

| Paper | Code |
|---|---|
| MINLP (Fischetti and Jo) | `MINLP1` in [`formulation.py`](formulation.py) |
| MILP | `MILP1` |
| eMILP | `MILP6` |
| plain GD | `train_classification.py --plain` |
| GD, p = 1, 0.7, 0.4, 0.1 | `train_classification.py --p <p>` (see [`ALGORITHM.md`](ALGORITHM.md)) |

The runs are named after the day they started: THURSDAY (2026-12-11), FRIDAY (2026-12-11/12) and
SATURDAY (2026-12-12/13).

---

## 1. Software and hardware

| Item | Version used |
|---|---|
| Python | 3.14.6 (Anaconda, 64-bit) |
| Gurobi (`gurobipy`) | 14.0.0 |
| PyTorch | 2.15.0+cpu |
| NumPy | 2.5.4 |
| scikit-learn | 1.9.0 (for moons, circles and blobs) |
| OS | Windows 11 |
| CPU | Intel Core Ultra 7 165H (16 cores, 22 threads), 15 GB RAM |

Every run uses **1 thread**: Gurobi `Threads = 1`, PyTorch `--threads 1`, and
`OMP_NUM_THREADS = MKL_NUM_THREADS = 1`, all set by `run_compare.py`. The recorded runs went 12
at a time (`--jobs 12`).

---

## 2. Data and training samples

**23 datasets.**
- **UCI data:** the 20 files in [`data/`](data/), from 16 UCI datasets, already cleaned and
  encoded (binary or numeric columns, label 0/1 in the last column).
  [`data/ABOUT.md`](data/ABOUT.md) gives the source of each file and every preprocessing step.
- **Generated data:** `moons`, `circles` and `blobs`, 1000 points each, from scikit-learn with
  `noise = 0`, `factor = 0.5` (circles), `centers = 2`, `n_features = 2`, `cluster_std = 1`
  (blobs) and `random_state = seed`.

**Training sample** (`train_classification.load_sample`, shared by the MIPs and GD):
1. **Rows:** N = 10 rows drawn without replacement with
   `numpy.random.default_rng(seed).choice(n_rows, N, replace=False)`.
2. **Labels:** y ∈ {−1, +1}; +1 is the larger class value.
3. **Scaling:** every feature is min-max scaled to [−1, 1] over the **whole** dataset.
4. **Out-of-sample rows:** every row not in the sample; out-of-sample accuracy is measured on them.

**Seeds.** For each dataset, `run_compare.py` takes the first 5 seeds from 20 upward whose sample
has no conflicting points (identical features with opposite labels). That gives 20–24 for every
dataset except two:

| Dataset | Seeds used | Skipped (conflict) |
|---|---|---|
| blood-transfusion-center | 20, 22, 23, 24, 25 | 21 |
| hepatitis | 21, 22, 23, 24, 25 | 20 |

That makes 23 × 5 = **115 samples**, the same for K = 5 and K = 10 and in all three runs. Each
result folder lists them in `seeds_<TAG>.csv`, and each run's JSON has its training rows
(`train_idx`, indices into the dataset).

**Network:** one hidden layer of K ReLU neurons, f(x) = Σ_k v_k max(0, w_k·x + b_k), with no
output bias. Sparsity counts the nonzero hidden weights and biases, as path products
v_k w_kj and v_k b_k (|·| > 10⁻⁶).

---

## 3. MIP settings (THURSDAY and SATURDAY)

**Common to every MIP run:**
- **Problem:** the network must fit the labels exactly, f(x_n) = y_n on every training point,
  with the fewest nonzero weights and biases.
- **Budget:** 900 s of **CPU time** of the process, counted from just after the data is loaded
  (model building counts). A Gurobi callback stops the solve; there is no wall-time cap.
- **Bounds:** path weights |v_k w_kj| ≤ W and path biases |v_k b_k| ≤ B; for MINLP1 also
  |v_k| ≤ 1. With retries, a run that ends without a network is solved again with every bound ×
  10, up to the given number of times, within the same 900 s.

| Run | Formulations | W | B | Retries |
|---|---|---|---|---|
| THURSDAY | MINLP1, MILP1 | 10 | 1 | up to 3 (×10 each) |
| SATURDAY | MILP6 | 10 | 100 | none: a sample with no network within the bounds is reported as infeasible (`NoSolution`) |

THURSDAY also ran two formulations that are not in the paper (`MILP5b`, and `MILP6` with the
THURSDAY bounds); their results are not included here.

**eMILP (MILP6): time allocation.** eMILP fixes the number k′ of neurons with v_k = −1 and solves
one subproblem per k′ = 1 … K−1 (k′ = 0 and K cannot fit both labels), closest to K/2 first, each
with a cutoff at the best objective found so far. Each subproblem gets its own CPU-time limit:

> limit of subproblem i = (CPU time left) × w_i / (sum of w_j over the subproblems not solved yet)

with the weights `SUBPROBLEM_WEIGHTS` in [`formulation.py`](formulation.py). With 900 s and no
subproblem ending early, the limits are:

| K | Order of k′ | Limits (s) |
|---|---|---|
| 5 | 2, 3, 1, 4 | 500, 200, 100, 100 |
| 10 | 5, 6, 4, 7, 3, 8, 2, 9, 1 | 300, 150, 150, 75, 75, 50, 50, 25, 25 |

Time left over by a subproblem that ends early is shared among the remaining ones in proportion
to their weights. A subproblem stopped at its limit does not end the loop. A run is **Optimal**
only if every subproblem finished; otherwise it is `TimeLimit`, with lower bound min(LB of the
timed-out subproblems, best objective). Such a run can end before 900 s without being optimal.
Each run's JSON records every subproblem (k′, status, time limit, CPU time, nodes, bounds).

**Commands** (from the repository root; each block is resumable):

```
python classification/run_compare.py --K 5  --formulations MINLP1 MILP1 --ps --no_plain --w_bound 10 --b_bound 1 --retries 3 --tag THURSDAY --jobs 12 --out_dir classification/results/CPAIOR/THURSDAY/compare_THURSDAY_N10_K5
python classification/run_compare.py --K 10 --formulations MINLP1 MILP1 --ps --no_plain --w_bound 10 --b_bound 1 --retries 3 --tag THURSDAY --jobs 12 --out_dir classification/results/CPAIOR/THURSDAY/compare_THURSDAY_N10_K10
python classification/run_compare.py --K 5  --formulations MILP6 --ps --no_plain --w_bound 10 --b_bound 100 --retries 0 --tag SATURDAY --jobs 12 --out_dir classification/results/CPAIOR/SATURDAY/compare_SATURDAY_N10_K5
python classification/run_compare.py --K 10 --formulations MILP6 --ps --no_plain --w_bound 10 --b_bound 100 --retries 0 --tag SATURDAY --jobs 12 --out_dir classification/results/CPAIOR/SATURDAY/compare_SATURDAY_N10_K10
```

`--ps` with no values and `--no_plain` turn off the GD runs. Each single run is then:

```
python classification/milp_classification.py --data <dataset> --N 10 --K <K> --seed <seed> --threads 1 --formulation <MINLP1|MILP1|MILP6> --time_limit 900 --w_bound <W> --b_bound <B> --retries <0|3> --out <file>.json
```

**Timing of the recorded runs:** each THURSDAY block took about 6–8 hours of real time with 12
runs in parallel (with the two formulations not included here); MILP6 with the THURSDAY bounds
took about 1 hour at K = 5 and 2 hours at K = 10.

---

## 4. GD settings (FRIDAY)

- **Methods:** plain GD (no sparsity step, λ = 0) and reweighted GD with p ∈ {1, 0.7, 0.4, 0.1}.
- **Fitting:** Adam on the MSE to the targets ±1, learning rate 0.01, λ = 0.005, nonzero
  threshold 10⁻⁶, initialization by `torch.manual_seed(seed)`.
- **Best iterate:** checked every 100 epochs: an iterate that fits every training point (right
  sign of f) with the fewest nonzeros; before any fit, the highest training accuracy, then the
  fewest nonzeros. It is the network reported.
- **Stopping:** at the first check where epoch ≥ max(3·e_best, e_best + 30 000) ("rule"), when
  900 s of CPU time are used ("budget"), or after 10⁷ epochs.

**Commands:**

```
python classification/run_compare.py --K 5  --no_milp --ps 1 0.7 0.4 0.1 --tag FRIDAY --jobs 12 --out_dir classification/results/CPAIOR/FRIDAY/compare_FRIDAY_N10_K5
python classification/run_compare.py --K 10 --no_milp --ps 1 0.7 0.4 0.1 --tag FRIDAY --jobs 12 --out_dir classification/results/CPAIOR/FRIDAY/compare_FRIDAY_N10_K10
```

Each single run is then:

```
python classification/train_classification.py --data <dataset> --N 10 --K <K> --seed <seed> [--plain | --p <p>] --threads 1 --cpu_budget 900 --out <file>.json
```

**How the recorded FRIDAY data was produced.** It differs from the commands above in three ways;
the final networks are the same:

1. **Copies (937 of 1 150 runs).** Runs that the stopping rule had ended within 300 s in two
   earlier experiments (same samples and settings, 300 s budget) were copied rather than rerun.
   The rule does not depend on the budget and training is deterministic, so a rerun gives the
   same network; this was checked on 66 reruns before the copy, and again for this repository
   (section 6). Each copy's JSON has `"copied": true` and `"copied_from"` (the original file in
   the development repository), and its row in `runs_FRIDAY.csv` has `copied` = 1. A copy keeps
   its original `args` (`cpu_budget` 300) and CPU times.
2. **Rerun with 900 s (213 runs):** the runs that the 300 s budget had stopped.
3. **Interrupted runs (88):** runs slowed by laptop standby or throttling were run again; for
   each, the version with the higher stop epoch was kept.

---

## 5. Outputs

All paths are relative to `classification/results/CPAIOR/`:

| Path | Content |
|---|---|
| `<TAG>/compare_<TAG>_N10_K{5,10}/runs_<TAG>.csv` | one row per run: method, sample, fit, nonzeros, accuracies, status, CPU time |
| `<TAG>/compare_<TAG>_N10_K{5,10}/seeds_<TAG>.csv` | the seeds used per dataset |
| `<TAG>/compare_<TAG>_N10_K{5,10}/runs/<dataset>_N10_s<seed>_<method>_<TAG>.json` | one run: arguments, training rows, status, objective, lower bound, CPU and wall time, training and out-of-sample accuracy, the final network (`W`, `b`, `v`); MIPs also every bound attempt and subproblem, GD the best iterate (`best`), the last iterate and the training history |
| same, `.log` | the run's console output |

The method is `MINLP1`, `MILP1` or `MILP6` for the MIPs, and `plain`, `p1`, `p0.7`, `p0.4` or
`p0.1` for GD. The recorded files were written by the development version of this code: their
`args` include options that this repository no longer has (e.g. `exact`, `cpu_time`,
`no_scale`), GD files have an unused `mse_floor`, and absolute paths in `args.out` and in the
logs were replaced by repository paths.

The paper's table and figures are rebuilt from these folders by
[`make_table.py`](make_table.py) (Table 1, written to `tables/table1.md`) and
[`make_figures.py`](make_figures.py) (Figs. 2–4, written to `figures/`).

---

## 6. What reproduces

**Exactly:** the training samples, the objective and network of MIP runs that end Optimal, and
the GD runs ended by the stopping rule (1 051 of the 1 150 FRIDAY runs), on a machine with the
same software.

**Not exactly:** CPU times, and runs stopped by the 900 s budget: MIP runs that end at the time
limit and the 99 FRIDAY runs that end on the budget, since how far a run gets in 900 CPU seconds
depends on the machine (and Gurobi's path on its version).

**Checked for this repository (2026-12-21):** 76 runs that finish quickly were rerun with the
code here and matched the recorded results in every field except times (status, objective, lower
bound, weights, accuracies; for eMILP every subproblem's status and objective; for GD the stop
epoch, best and last iterate and the whole training history):
- eMILP: all 5 seeds of balloons-adult-or-stretch and blobs (K = 5), and of
  balloons-adult-or-stretch and acute-inflam-urinary (K = 10), through `run_compare.py`;
- GD, all five settings: all 5 seeds of blood-transfusion-center (K = 5) and
  balloons-yellow-and-small (K = 10), through `run_compare.py`;
- MINLP: hepatitis s23 and balloons-adult-or-stretch s23 (K = 5); MILP:
  balloons-adult-or-stretch s23 and acute-inflam-urinary s20 (K = 5), blobs s21 and
  acute-inflam-urinary s21 (K = 10), with the command `run_compare.py` issues.

No MINLP run at K = 10 was proven optimal within 900 s; a 60 s run on hepatitis s21 behaved as
recorded (objective 1, lower bound 0). The bound-retry path was not rerun: the quickest recorded
case needed 831 s to prove its first attempt infeasible.
