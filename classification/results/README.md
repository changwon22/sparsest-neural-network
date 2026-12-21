# Recorded runs

`reproduce_figures.ipynb` and the scripts that build the paper's table and figures read the
recorded runs from `CPAIOR/` in this folder. Each run folder must contain the run table
`runs_<TAG>.csv` and the result files `runs/*.json`:

```
CPAIOR/
  THURSDAY/compare_THURSDAY_N10_K5/     runs_THURSDAY.csv, seeds_THURSDAY.csv, runs/*_THURSDAY.json
  THURSDAY/compare_THURSDAY_N10_K10/
  SATURDAY/compare_SATURDAY_N10_K5/     runs_SATURDAY.csv, seeds_SATURDAY.csv, runs/*_SATURDAY.json
  SATURDAY/compare_SATURDAY_N10_K10/
  FRIDAY/compare_FRIDAY_N10_K5/         runs_FRIDAY.csv, seeds_FRIDAY.csv, runs/*_FRIDAY.json
  FRIDAY/compare_FRIDAY_N10_K10/
```

A result file is named `<dataset>_N10_s<seed>_<method>_<TAG>.json`. The method is `MINLP1`,
`MILP1`, `MILP5b` or `MILP6` for the MIPs, and `plain`, `p1`, `p0.7`, `p0.4` or `p0.1` for
gradient descent. Each file holds the run's arguments, its training rows (`train_idx`), its
status, objective, bound and CPU time, its training and out-of-sample accuracy, and the final
network (`W`, `b`, `v`). The `.log` file next to it is the solver or training log.

[`../CPAIOR_RUNS.md`](../CPAIOR_RUNS.md) describes every setting of these runs. The commands
that regenerate them are in the top-level [README](../../README.md).
