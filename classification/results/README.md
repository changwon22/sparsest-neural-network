# Recorded runs

The runs summarized in the paper, read by `make_table.py`, `make_figures.py` and
`reproduce_figures.ipynb`:

```
CPAIOR/
  THURSDAY/compare_THURSDAY_N10_K5/     MINLP1, MILP1    runs_THURSDAY.csv, seeds_THURSDAY.csv, runs/*.json, runs/*.log
  THURSDAY/compare_THURSDAY_N10_K10/
  SATURDAY/compare_SATURDAY_N10_K5/     MILP6 (eMILP)    runs_SATURDAY.csv, seeds_SATURDAY.csv, runs/*
  SATURDAY/compare_SATURDAY_N10_K10/
  FRIDAY/compare_FRIDAY_N10_K5/         GD               runs_FRIDAY.csv, seeds_FRIDAY.csv, runs/*
  FRIDAY/compare_FRIDAY_N10_K10/
```

115 samples per K and method: 1 840 runs in all. A run's files are named
`<dataset>_N10_s<seed>_<method>_<TAG>.json / .log`, with method `MINLP1`, `MILP1` or `MILP6` for
the MIPs and `plain`, `p1`, `p0.7`, `p0.4` or `p0.1` for gradient descent. The JSON holds the
run's arguments, its training rows (`train_idx`), its status, objective, bound and CPU time, its
training and out-of-sample accuracy, and the final network (`W`, `b`, `v`); the `.log` is its
console output.

[`../CPAIOR_RUNS.md`](../CPAIOR_RUNS.md) describes every setting of these runs and gives the
commands that regenerate them.
