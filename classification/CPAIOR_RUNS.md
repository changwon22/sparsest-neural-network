# CPAIOR runs: how to reproduce them

This document describes the two experiment runs behind the CPAIOR paper, **THURSDAY** (the MIP formulations) and **FRIDAY** (gradient descent), well enough to regenerate their data, rerun them, and rebuild the paper's table and figures. The full experiment log, with every decision and check, is in the experiment log (EXPERIMENTS.md in the development repository, not included here), sections 16–18.

**Names used in the paper:**

| Paper | Code |
|---|---|
| MILP | `MILP1` |
| eMILP | `MILP6` (MILP5b plus a time limit per subproblem) |
| GD (plain) | `train_classification.py --plain` |
| GD, p = 1, 0.7, 0.4, 0.1 | `train_classification.py --p <p>` (reweighted ℓ1 / ℓp path norm; see [ALGORITHM.md](ALGORITHM.md)) |

THURSDAY also ran `MINLP1` and `MILP5b`, which are not in the paper's table.

**Result files are not on GitHub.** `classification/results/` is git-ignored. The results are in `classification/results/CPAIOR/` on the machine that ran them (see [the folder layout](#outputs) below). The code that produced them is in this repository:
- **Solver code:** the formulations, `milp_classification.py` and `train_classification.py` are exactly as in commit `ebc2f5d` (2026-12-11 05:19). The THURSDAY run started 13 seconds later.
- **Driver and plotting scripts:** added or changed in the commit that adds this document.

---

## 1. Software and hardware

| Item | Version used |
|---|---|
| Python | 3.14.6 (Anaconda, Windows, 64-bit) |
| Gurobi (`gurobipy`) | 14.0.0 (needs a license) |
| PyTorch | 2.15.0+cpu |
| NumPy | 2.5.4 |
| scikit-learn | 1.9.0 (for moons, circles and blobs) |
| pandas / matplotlib | 3.0.3 / used for the plots |
| OS | Windows 11 |
| CPU | Intel Core Ultra 7 165H (16 cores, 22 threads), 15 GB RAM |

`requirements.txt` lists only torch, numpy and matplotlib. scikit-learn and gurobipy must be installed as well.

Every run uses **1 thread**: Gurobi `--threads 1`, PyTorch `--threads 1`, and `OMP_NUM_THREADS = MKL_NUM_THREADS = 1`, set by `run_compare.py`. 12 runs go in parallel (`--jobs 12`).

---

## 2. Data

**23 datasets.**
- **UCI data:** the 20 files in [classification/data/](data/), from 16 UCI datasets. They are already cleaned and encoded: binary or numeric columns only, label 0/1 in the last column. [classification/data/ABOUT.md](data/ABOUT.md) gives the source of each file and every preprocessing step, so the files can be rebuilt from UCI.
- **Generated data:** `moons`, `circles` and `blobs` come from scikit-learn, with `n_samples = 1000`, `noise = 0`, `factor = 0.5` (circles), `centers = 2`, `n_features = 2`, `cluster_std = 1` (blobs) and `random_state = seed`. A different scikit-learn version could in principle generate different points.

**Training sample** (`train_classification.load_sample`, shared by the MIP and the gradient code):
1. **Rows:** N = 10 rows are drawn without replacement with `numpy.random.default_rng(seed).choice(n_rows, N, replace=False)`.
2. **Labels:** the labels become y ∈ {−1, +1}, and +1 is the larger class value.
3. **Scaling:** every feature is min-max scaled to [−1, 1] over the **whole** dataset, not only the sample.
4. **Out-of-sample rows:** every row not in the sample. Out-of-sample accuracy is measured on them.

**Seeds.** For each dataset, `run_compare.py` takes the first 5 seeds from 20 upward whose sample has no conflicting points (identical features with opposite labels). The result is 20–24 for every dataset except two:

| Dataset | Seeds used | Skipped (conflict) |
|---|---|---|
| blood-transfusion-center | 20, 22, 23, 24, 25 | 21 |
| hepatitis | 21, 22, 23, 24, 25 | 20 |

That makes 23 × 5 = **115 samples**. The same samples are used for both K = 5 and K = 10, and in both runs. Each result folder lists them in `seeds_<TAG>.csv`. Each run's JSON has the exact training rows (`train_idx`, indices into the data file) and all arguments (`args`).

**Network:** one hidden layer of K ReLU neurons, f(x) = Σ_k v_k max(0, w_k·x + b_k), with no output bias. Sparsity counts the nonzero hidden weights and biases (|·| > 10⁻⁶).

---

## 3. THURSDAY: MIP formulations (2026-12-11)

**Settings, per run:**
- **Method and samples:** one formulation on one sample; N = 10, K = 5 or K = 10.
- **Problem:** `--exact`, so the network must output f(x_n) = y_n exactly on every training point, with the fewest nonzeros.
- **Bounds:**
  - path weight |v_k w_kj| ≤ W = 10 and path bias |v_k b_k| ≤ B = 1;
  - |v_k| ≤ 1, for MINLP1 only;
  - if no solution is found, up to 3 retries with all bounds × 10, within the same budget.
  - 224 of the 230 MILP6 runs ended with W = 10 and B = 1; 6 used the retry.
- **Budget:** 900 s of **CPU time** of the process (`--cpu_time`), counted from just after loading the data, with no wall-time cap. Gurobi is stopped by a callback.
- **Order of runs:** 12 in parallel, MINLP1 first, then MILP1, MILP5b and MILP6.

**Optional experiments.** To use refined weight and bias bounds with a single
attempt, run `python classification/run_thursday.py --refinedbounds --steps run`. All steps
use `classification/results/CPAIOR/THURSDAY_REFINED/`. The bounds are heuristic for
mixed-label samples with more than $K$ distinct training inputs. The solver
marks these runs in the log, JSON and comparison CSV. Optimality applies
within the refined bounds.

To evaluate bounds that preserve a sparsest network, use
`python classification/run_thursday.py --globalbounds --steps run`. This writes to
`classification/results/CPAIOR/THURSDAY_GLOBAL/`. The original paper runs used the fixed
starting bounds above. See [Global bounds](GLOBAL_BOUNDS.md) for the proof,
numerical limitations and the command to generate the bounds table without solving.

**eMILP (MILP6), in short.** It solves one subproblem per number k′ = 1 … K−1 of active neurons, closest to K/2 first. Each subproblem gets its own time limit, a share of the 900 s:
- K = 5: 500, 200, 100, 100 s;
- K = 10: 300, 150, 150, 75, 75, 50, 50, 25, 25 s.

Time left by a subproblem that finishes early moves on to the next ones. A run is **Optimal** only if every subproblem finished. Otherwise it is `TimeLimit`, with LB = min(LB of the timed-out subproblems, UB). Such a run can therefore end before 900 s without being optimal. Details: the experiment log (EXPERIMENTS.md in the development repository, not included here) §16 and `formulation.py` (`SUBPROBLEM_WEIGHTS`, `_symmetry_loop`).

**Command.** Run from the repository root, once per block. This is exactly what `run_thursday.py` executes:

```
python classification/run_compare.py --Ns 10 --K 5  --formulations MINLP1 MILP1 MILP5b MILP6 --ps --no_plain --cpu_budget 900 --w_bound 10 --b_bound 1 --tag THURSDAY --jobs 12 --out_dir classification/results/CPAIOR/THURSDAY/compare_THURSDAY_N10_K5
python classification/run_compare.py --Ns 10 --K 10 --formulations MINLP1 MILP1 MILP5b MILP6 --ps --no_plain --cpu_budget 900 --w_bound 10 --b_bound 1 --tag THURSDAY --jobs 12 --out_dir classification/results/CPAIOR/THURSDAY/compare_THURSDAY_N10_K10
```

`--ps` with no values and `--no_plain` turn off the gradient runs. Each single run is then:

```
python classification/milp_classification.py --data <dataset> --N 10 --K <K> --seed <seed> --exact --threads 1 --formulation <MILP6|MILP1|MILP5b|MINLP1> --time_limit 900 --cpu_time --w_bound 10 --b_bound 1 --out <file>.json
```

**Single driver command:** `python classification/run_thursday.py` runs both blocks and then the plots. The original run also had a third block, (N, K) = (20, 5). It was stopped before any run finished, is **not** part of the CPAIOR results, and has been removed from the driver.

**Timing.**
- **Real time:** each block took about 6–8 hours of real time, with 12 runs in parallel and all four formulations. The MILP6 part took about 1 hour at K = 5 and 2 hours at K = 10.
- **MILP6 CPU time:** 18.2 CPU hours in total.

---

## 4. FRIDAY: gradient descent (2026-12-11/12)

**Settings, per run:**
- **Method and samples:** plain GD, or reweighted GD with p ∈ {1, 0.7, 0.4, 0.1}, on the same 115 samples, N = 10, K = 5 or K = 10.
- **Fitting:** Adam on the MSE to the targets ±1, with learning rate 0.01, λ = 0.005 (λ = 0 for plain) and nonzero threshold 10⁻⁶. The initialization is set by `torch.manual_seed(seed)`.
- **Best iterate:** checked every 100 epochs. The best iterate is chosen in this order: an iterate that fits every training point (correct sign of f) with the fewest nonzeros; if none fits, the highest training accuracy, then the fewest nonzeros. It is the network reported.
- **Stopping:**
  - **rule:** stop at the first check where epoch ≥ max(3·e_best, e_best + 30 000), where e_best is the epoch of the best iterate;
  - **budget:** or when 900 s of CPU time are used;
  - **cap:** at most 10⁷ epochs.

**Command.** Run from the repository root:

```
python classification/run_compare.py --Ns 10 --K 5  --no_milp --ps 1 0.7 0.4 0.1 --cpu_budget 900 --tag FRIDAY --jobs 12 --out_dir classification/results/CPAIOR/FRIDAY/compare_FRIDAY_N10_K5
python classification/run_compare.py --Ns 10 --K 10 --no_milp --ps 1 0.7 0.4 0.1 --cpu_budget 900 --tag FRIDAY --jobs 12 --out_dir classification/results/CPAIOR/FRIDAY/compare_FRIDAY_N10_K10
```

Each single run is then:

```
python classification/train_classification.py --data <dataset> --N 10 --K <K> --seed <seed> [--plain | --p <p>] --threads 1 --epochs 10000000 --eval_every 100 --cpu_budget 900 --stop_mult 3 --stop_patience 30000 --log_every 1000 --out <file>.json
```

**How the recorded FRIDAY data was produced.** It differs from the clean rerun above in three ways, and the final networks are the same:

1. **Copies instead of reruns (937 of 1 150 runs).** Runs that the stopping rule had ended within 300 s in experiments 8 and 9 (same samples, same settings, 300 s budget) were copied rather than rerun.
   - **Why the result is the same:** the rule does not depend on the budget, and training is deterministic. That was checked twice: 20 runs rerun gave identical weights and stop epochs, and so did 46 runs compared in the second check.
   - **How copies are marked:** each copy's JSON has `"copied": true` and `"copied_from"`, and its row in `runs_FRIDAY.csv` has `copied` = 1.
   - **Caveat:** a copy keeps its original `args` (`cpu_budget` 300) and CPU times, so its CPU times are not comparable with the other runs'.
   - **Where this is done:** `run_friday.py --steps copy`. It needs the experiment 8 and 9 folders `classification/results/compare_20261205_134728` and `classification/results/compare_20261206_040848_K10`, which are not on GitHub.
2. **Rerun with 900 s (213 runs):** the runs that the 300 s budget had stopped.
3. **Interrupted runs (88):** runs slowed by laptop standby or throttling were run again. For each, the version with the **higher stop epoch** was kept (`run_friday.py --steps select`). The other version is in `interrupted_backup/superseded/`.

**What reproduces exactly, and what does not.**
- **Rule-stopped runs** give the same final network on any machine with the same software. That covers 1 051 of the 1 150 runs.
- **The 99 runs stopped by the 900 s budget** depend on how many epochs fit in 900 CPU seconds, which depends on the machine. A faster machine reaches a later epoch and can find a sparser network.
  - **Machine speed:** FRIDAY ran at about 0.8–0.9 of the epochs per CPU second of experiments 8–9.
  - **Direction of the effect:** more epochs never made a network denser in these runs (best iterate).

The same holds for the MIP runs. Optimal runs reproduce their objective. Runs that reach the time limit depend on how far Gurobi gets in 900 s of CPU time, and Gurobi's path can also change with its version.

---

## 5. Outputs

All paths are relative to `classification/results/CPAIOR/`:

| Path | Content | Written by |
|---|---|---|
| `THURSDAY/compare_THURSDAY_N10_K{5,10}/` | `runs_THURSDAY.csv` (one row per run), `seeds_THURSDAY.csv`, `summary_THURSDAY.md`, `progress_THURSDAY.log`, `runs/<dataset>_N10_s<seed>_<method>_THURSDAY.json / .log` | `run_compare.py` (via `run_thursday.py`) |
| `THURSDAY/performance_profiles/` | performance profiles of the two blocks | `plot_performance_profiles.py` (via `run_thursday.py --steps plots`) |
| `THURSDAY/scatter_plots/` | scatter plots of four formulation pairs (MILP1–MILP5b, MILP1–MILP6, MILP5b–MILP6, MINLP1–MILP6), labeled with code names | `run_thursday.py --steps plots` |
| `FRIDAY/compare_FRIDAY_N10_K{5,10}/` | same files with tag FRIDAY, plus `interrupted_backup/` | `run_compare.py`, `run_friday.py` |
| `FRIDAY/report_FRIDAY.md` | GD tables, 300 s vs. 900 s | `run_friday.py --steps report` |
| `SATURDAY/compare_SATURDAY_N10_K{5,10}/`, `SATURDAY/report_SATURDAY.md` | MILP6 only, W = 10, B = 100, no retries (EXPERIMENTS.md §19) | `run_saturday.py` |
| `eMILP_vs_GD_<v>.md` | paper table: eMILP vs. MINLP, MILP and every GD setting, in HTML and LaTeX | `python classification/make_cpaior_table.py` |
| `scatter_plots/scatter_plots_MILP_eMILP_<v>.png / .eps` | scatter plots MILP vs. eMILP (CPU time and objective) | `python classification/plot_cpaior.py` |
| `scatter_plots/scatter_plots_bestpGD_eMILP_sparsity_accuracy_<v>.png / .eps` | scatter plots eMILP vs. the best sparsified GD (nonzeros, out-of-sample accuracy) | `python classification/plot_cpaior.py` |
| `performance_profiles/performance_profiles_MINLP_MILP_eMILP_<v>.png / .eps` | performance profiles of MINLP, MILP and eMILP | `python classification/plot_cpaior.py` |

**Versions of the paper table and figures (`<v>`, from 2026-12-13).** Each file name ends in the version of the data it uses; both scripts build every version by default, or one with `--version v02` (figures) / `v02` (table).

| Version | eMILP (MILP6) | MINLP, MILP | GD |
|---|---|---|---|
| `v01` | THURSDAY: W = 10, B = 1, up to 3 retries with the bounds ×10 | THURSDAY | FRIDAY |
| `v02` | SATURDAY: W = 10, B = 100, no retries (infeasible reported as such) | THURSDAY (W = 10, B = 1, retries) | FRIDAY |

The v01 files are the earlier unversioned outputs, renamed; rebuilt with the versioned scripts they are pixel-identical (PNG) and the table rows are unchanged.
| `checks_exact_fit/` | check of the cases where GD is sparser than a proven-optimal eMILP (EXPERIMENTS.md §17) | scripts inside that folder |

**Each run's JSON** has:
- the arguments, the training rows (`train_idx`) and the status;
- the objective (sparsity), LB, gap, and CPU and wall times;
- training and out-of-sample accuracy;
- the final network (`W`, `b`, `v`).

A MIP run's JSON also records every bound attempt and subproblem. A GD run's JSON has the best iterate under `best`.

The table and plots are rebuilt from the result folders, with no arguments, from the repository root:

```
python classification/make_cpaior_table.py
python classification/plot_cpaior.py
python classification/run_thursday.py --steps plots
python classification/run_friday.py --steps report
```

**On GitHub (from 2026-12-13):** the paper tables `eMILP_vs_GD_v*.md` and every file in `scatter_plots/` and `performance_profiles/`, through exceptions in `.gitignore`; everything else under `classification/results/` stays ignored. A new version's files (e.g. `_v03`) are picked up automatically.

**Not on GitHub:** the run data (`THURSDAY/`, `FRIDAY/`, `SATURDAY/`), and the scripts in `checks_exact_fit/` (`gd_outputs.py`, `emilp_variants.py`) are in the git-ignored results folder.

---

## 6. Reproducing from scratch, in short

1. Install the software in §1, including a Gurobi license.
2. Run the two THURSDAY commands (§3), or `python classification/run_thursday.py`, and the two FRIDAY commands (§4) from the repository root. Don't use `run_friday.py` for a clean rerun: it copies from experiments 8–9. They are resumable: rerunning a command skips the runs that already have a JSON. Keep the computer from sleeping; standby slows or stalls the runs in progress.
3. Run the four rebuild commands in §5.

**Expected differences from the recorded results:**
- CPU times;
- budget-stopped GD runs and `TimeLimit` MIP runs, which can end slightly sparser or denser on a different machine.

Samples, data, optimal MIP objectives and rule-stopped GD networks are identical.
