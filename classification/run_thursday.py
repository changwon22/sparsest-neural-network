"""TEMPORARY driver for the THURSDAY run: MINLP1, MILP1, MILP5b and MILP6 on the cases
(N, K) = (10, 5) and (10, 10) of experiments 8-16 (a third case, (20, 5), was dropped; see CASES),
with

    900 s of CPU time per run (no wall-time cap), 1 thread
    weight bound W = 10: |path weight| |v_k w_kj| <= 10 in the first attempt (retries x10);
    bias bound kept at 1 (change B_BOUND below)

on the same samples as before (the seeds are chosen as in every run_compare.py run). Nothing
already recorded is touched: everything goes to classification/results/CPAIOR/THURSDAY/ and every file written
carries "THURSDAY" in its name:

    classification/results/CPAIOR/THURSDAY/compare_THURSDAY_N{N}_K{K}/     runs_THURSDAY.csv, status_THURSDAY.md,
        progress_THURSDAY.log, seeds_THURSDAY.csv, summary_THURSDAY.md,
        runs/<dataset>_N{N}_s<seed>_<method>_THURSDAY.json / .log
    classification/results/CPAIOR/THURSDAY/performance_profiles/performance_profile_N{N}_K{K}_THURSDAY.png / .eps
    classification/results/CPAIOR/THURSDAY/scatter_plots/scatter_plots_<A>_<B>_THURSDAY.png / .eps
    classification/results/CPAIOR/THURSDAY/report_THURSDAY.md                 tables, paired comparisons
    classification/results/CPAIOR/THURSDAY/run_THURSDAY_console.txt           this script's log (if started as below)

Steps (all by default, in this order; each can be run alone with --steps):
  run      run_compare.py for each case (resumable: rerunning the script skips finished runs)
  plots    performance profiles and scatter plots for these runs
  report   report_THURSDAY.md

One terminal command, from the repository root, in PowerShell; it runs detached, so closing the
terminal does not stop it:

    Start-Process C:\\ProgramData\\anaconda3\\python.exe -ArgumentList 'classification\\run_thursday.py' -RedirectStandardOutput classification\\results\\CPAIOR\\THURSDAY\\run_THURSDAY_console.txt -WindowStyle Hidden

(or in the foreground: C:\\ProgramData\\anaconda3\\python.exe classification\\run_thursday.py)
Progress: classification/results/CPAIOR/THURSDAY/compare_THURSDAY_N{N}_K{K}/status_THURSDAY.md.

Duration: 920 runs, most of MINLP1's and many others' using the full 900 s; on 2026-12-11 it took
about 6 h (K = 5) + 8 h (K = 10) with 12 runs in parallel.

Use --globalbounds or --refinedbounds for sample-specific bounds without retries.
All steps then use THURSDAY_GLOBAL/ or THURSDAY_REFINED/ under classification/results/CPAIOR/.
"""
import argparse
import csv
import datetime
import os
import statistics as st
import subprocess
import sys

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)
from bound_options import add_bound_options, bound_flags, bound_mode, bound_tag  # noqa: E402

RESULTS = os.path.join(SRC, 'results')

# ── settings of the THURSDAY run ─────────────────────────────────────────────
RUN_TAG = 'THURSDAY'
TAG = RUN_TAG
METHODS = ['MINLP1', 'MILP1', 'MILP5b', 'MILP6']
# (N, K, expected runs per method). The run also had a third block, (20, 5, 95), stopped before
# any run finished and dropped (2026-12-11); removed here so the driver matches the CPAIOR results.
CASES = [(10, 5, 115), (10, 10, 115)]
TIME_LIMIT = 900.0
W_BOUND, B_BOUND = 10.0, 1.0
JOBS = 12
# results of the CPAIOR runs live in classification/results/CPAIOR/ (moved there from classification/results/ on
# 2026-12-12; paths written inside older result files still name the old location)
GROUP = 'CPAIOR'
BASE = os.path.join(RESULTS, GROUP, TAG)               # classification/results/CPAIOR/THURSDAY
# scatter plots: (x method, y method)
SCATTER_PAIRS = [('MILP1', 'MILP5b'), ('MILP1', 'MILP6'), ('MILP5b', 'MILP6'), ('MINLP1', 'MILP6')]


def folder(N, K):
    """Run folder, relative to classification/results (as the plot scripts expect)."""
    return os.path.join(GROUP, TAG, f'compare_{TAG}_N{N}_K{K}')


def log(msg):
    print(f'[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}', flush=True)


def n_done(N, K):
    d = os.path.join(RESULTS, folder(N, K), 'runs')
    return len([p for p in os.listdir(d) if p.endswith(f'_{TAG}.json')]) if os.path.isdir(d) else 0


# ── steps ─────────────────────────────────────────────────────────────────────
def step_run(mode=None):
    bounds = bound_flags(mode, W_BOUND, B_BOUND)
    for N, K, n_exp in CASES:
        total = n_exp * len(METHODS)
        done = n_done(N, K)
        if done >= total:
            log(f'N={N} K={K}: all {total} runs already done')
            continue
        log(f'N={N} K={K}: running ({done} of {total} done) into results/{folder(N, K)}')
        cmd = [sys.executable, os.path.join(SRC, 'run_compare.py'), '--Ns', str(N), '--K', str(K),
               '--formulations', *METHODS, '--ps', '--no_plain',
               '--cpu_budget', str(TIME_LIMIT), *bounds,
               '--tag', RUN_TAG, '--jobs', str(JOBS), '--out_dir', os.path.join(RESULTS, folder(N, K))]
        code = subprocess.call(cmd)
        done = n_done(N, K)
        log(f'N={N} K={K}: run_compare exited with {code}; {done} of {total} runs have results')
        if done < total:
            raise SystemExit(f'N={N} K={K}: {total - done} runs missing; rerun this script to resume')


def step_plots():
    import plot_performance_profiles as P
    import plot_scatter_milp1_milp4 as S
    log('performance profiles')
    P.TAG, P.TIME_LIMIT = TAG, TIME_LIMIT
    P.METHODS = [m for m in ('MILP6', 'MILP5b', 'MILP1', 'MINLP1') if m in METHODS]
    out = os.path.join(BASE, 'performance_profiles')
    for N, K, _ in CASES:
        data, n = P.load_case(N, [folder(N, K)], 'valid')
        if data:
            print('  saved', P.plot_case(N, K, data, n, out, P.LABELS))
    log('scatter plots')
    S.TAG, S.TIME_LIMIT = TAG, TIME_LIMIT
    S.FOLDERS = {m: {(N, K): folder(N, K) for N, K, _ in CASES} for m in METHODS}
    S.CASE_LIST = [(N, K) for N, K, _ in CASES]
    S.FIGURES = {f'{a}_{b}': (a, b, f'scatter_plots_{a}_{b}_{TAG}') for a, b in SCATTER_PAIRS}
    argv = sys.argv
    sys.argv = [argv[0], '--out_dir', os.path.join(BASE, 'scatter_plots')]
    try:
        S.main()
    finally:
        sys.argv = argv


def load(N, K, method):
    path = os.path.join(RESULTS, folder(N, K), f'runs_{TAG}.csv')
    if not os.path.exists(path):
        return {}
    with open(path, encoding='utf-8') as f:
        return {(r['dataset'], r['seed']): r for r in csv.DictReader(f)
                if r['method'] == method and int(r['N']) == N}


def step_report(mode=None):
    from report_tables import overview_rows, paired_row
    stamp = f'{datetime.datetime.now():%Y-%m-%d %H:%M}'
    bounds = (f'per-sample {mode} bounds and indicator constraints, no retries' if mode else
              f'weight bound W = {W_BOUND:g}, bias bound B = {B_BOUND:g} (×10 per retry)')
    L = [f'# {TAG} run: {", ".join(METHODS)}', '',
         f'*Written by `classification/run_thursday.py` on {stamp}.*', '',
         f'Same samples as experiments 8–16. Each run: {TIME_LIMIT:g} s of CPU time (no wall-time '
         f'cap), 1 thread, `--exact` with {bounds}. MILP6 time limits per '
         'subproblem: `formulation.SUBPROBLEM_WEIGHTS`, scaled to the budget.', '',
         '**Sparser B / A**: samples where both fit and one has fewer counted nonzeros.', '',
         '| N | method | fit | spars (fit) | oos acc | CPU s | optimal |',
         '|---|---|---|---|---|---|---|']
    paired = ['| comparison (A → B) | optimal A → B | optimal only A / only B | fit only A / only B '
              '| both optimal | CPU, both optimal (s) | ratio B / A | faster B / A (p) | sparser B / A |',
              '|---|---|---|---|---|---|---|---|---|']
    notes = []
    if mode == 'refined':
        notes.append('- Optimality applies within the refined bounds. The bounds are heuristic '
                     'for mixed labels when K is below the number of distinct training inputs.')
    for N, K, n_exp in CASES:
        data = {m: load(N, K, m) for m in METHODS}
        if any(len(d) != n_exp for d in data.values()):
            notes.append(f'- N = {N}, K = {K}: ' + ', '.join(f'{m} {len(d)} of {n_exp}'
                                                             for m, d in data.items())
                         + ' runs; not reported yet.')
            continue
        L += overview_rows(N, K, data)
        for a, b in (('MILP5b', 'MILP6'), ('MILP1', 'MILP6'), ('MILP1', 'MILP5b'),
                     ('MINLP1', 'MILP6')):
            if a in data and b in data:
                paired.append(paired_row(N, K, data[a], data[b], a, b, notes))
    L += [''] + paired + ['']
    if notes:
        L += ['**Notes**', ''] + notes + ['']
    L += [f'Plots: `performance_profiles/*_{TAG}.png` and `scatter_plots/*_{TAG}.png` next to this '
          'file.']
    os.makedirs(BASE, exist_ok=True)
    path = os.path.join(BASE, f'report_{TAG}.md')
    with open(path, 'w', encoding='utf-8', newline='') as f:
        f.write('\n'.join(L) + '\n')
    log(f'report written: {path}')


STEPS = {'run': step_run, 'plots': step_plots, 'report': step_report}


def main():
    global TAG, BASE
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--steps', nargs='+', choices=list(STEPS), default=list(STEPS))
    add_bound_options(ap)
    args = ap.parse_args()
    mode = bound_mode(args)
    TAG = bound_tag(RUN_TAG, mode)
    BASE = os.path.join(RESULTS, GROUP, TAG)
    os.makedirs(BASE, exist_ok=True)
    for s in args.steps:
        if s == 'plots':
            step_plots()
        else:
            STEPS[s](mode)
    log('done')


if __name__ == '__main__':
    main()
