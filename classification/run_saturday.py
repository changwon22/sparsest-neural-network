"""Driver for the SATURDAY run: MILP6 (eMILP) only, on the cases (N, K) = (10, 5) and (10, 10)
of the THURSDAY run, with a looser bias bound:

    900 s of CPU time per run (no wall-time cap), 1 thread, --exact (as THURSDAY)
    weight bound W = 10 and bias bound B = 100: |v_k w_kj| <= 10, |v_k b_k| <= 100
    (THURSDAY: W = 10, B = 1)
    no retries: if no network exists within these bounds, the run is reported as infeasible
    instead of being retried with the bounds x10 (THURSDAY: up to 3 retries)

Only MILP6 is run: nothing else depends on the bias bound (GD has no bounds; MINLP1, MILP1 and
MILP5b are not rerun). Same samples as THURSDAY (seeds chosen as in every run_compare.py run;
the report checks that they match).

Statuses (from formulation._symmetry_loop): Optimal; TimeLimit (with or without a network);
NoSolution = every k' subproblem proven infeasible, i.e. no network fits exactly within
W = 10, B = 100. The report calls NoSolution "infeasible".

Output, nothing outside it is touched; every file written carries "SATURDAY" in its name:

    classification/results/CPAIOR/SATURDAY/compare_SATURDAY_N{N}_K{K}/    runs_SATURDAY.csv, status_SATURDAY.md,
        progress_SATURDAY.log, seeds_SATURDAY.csv, runs/<dataset>_N{N}_s<seed>_MILP6_SATURDAY.json / .log
    classification/results/CPAIOR/SATURDAY/report_SATURDAY.md            vs. THURSDAY's MILP6 (B = 1)
    classification/results/CPAIOR/SATURDAY/run_SATURDAY_console.txt      this script's log (if started as below)

Steps (both by default; each alone with --steps): run (resumable), report.

One terminal command, from the repository root, in PowerShell; it runs detached:

    Start-Process C:\\ProgramData\\anaconda3\\python.exe -ArgumentList 'classification\\run_saturday.py' -RedirectStandardOutput classification\\results\\CPAIOR\\SATURDAY\\run_SATURDAY_console.txt -WindowStyle Hidden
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
RESULTS = os.path.join(SRC, 'results')

# ── settings of the SATURDAY run ─────────────────────────────────────────────
TAG = 'SATURDAY'
METHODS = ['MILP6']
CASES = [(10, 5, 115), (10, 10, 115)]          # (N, K, expected runs per method)
TIME_LIMIT = 900.0
W_BOUND, B_BOUND = 10.0, 100.0
RETRIES = 0
JOBS = 12
GROUP = 'CPAIOR'
BASE = os.path.join(RESULTS, GROUP, TAG)        # classification/results/CPAIOR/SATURDAY
REF_TAG, REF_B = 'THURSDAY', 1.0                # the run compared with in the report


def folder(N, K, tag=TAG):
    """Run folder, relative to classification/results."""
    return os.path.join(GROUP, tag, f'compare_{tag}_N{N}_K{K}')


def log(msg):
    print(f'[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}', flush=True)


def n_done(N, K):
    d = os.path.join(RESULTS, folder(N, K), 'runs')
    return len([p for p in os.listdir(d) if p.endswith(f'_{TAG}.json')]) if os.path.isdir(d) else 0


def step_run():
    for N, K, n_exp in CASES:
        total = n_exp * len(METHODS)
        done = n_done(N, K)
        if done >= total:
            log(f'N={N} K={K}: all {total} runs already done')
            continue
        log(f'N={N} K={K}: running ({done} of {total} done) into results/{folder(N, K)}')
        cmd = [sys.executable, os.path.join(SRC, 'run_compare.py'), '--Ns', str(N), '--K', str(K),
               '--formulations', *METHODS, '--ps', '--no_plain',
               '--cpu_budget', str(TIME_LIMIT), '--w_bound', str(W_BOUND), '--b_bound', str(B_BOUND),
               '--retries', str(RETRIES),
               '--tag', TAG, '--jobs', str(JOBS), '--out_dir', os.path.join(RESULTS, folder(N, K))]
        code = subprocess.call(cmd)
        done = n_done(N, K)
        log(f'N={N} K={K}: run_compare exited with {code}; {done} of {total} runs have results')
        if done < total:
            raise SystemExit(f'N={N} K={K}: {total - done} runs missing; rerun this script to resume')


def load(N, K, method, tag=TAG):
    path = os.path.join(RESULTS, folder(N, K, tag), f'runs_{tag}.csv')
    if not os.path.exists(path):
        return {}
    with open(path, encoding='utf-8') as f:
        return {(r['dataset'], r['seed']): r for r in csv.DictReader(f)
                if r['method'] == method and int(r['N']) == N}


def outcome(r):
    """Optimal / TimeLimit, network / TimeLimit, none / Infeasible (no network within bounds)."""
    if r['status'] == 'NoSolution':
        return 'infeasible'
    if r['status'] == 'Optimal':
        return 'optimal'
    return 'time limit, network' if r['spars'] != '' else 'time limit, none'


def step_report():
    stamp = f'{datetime.datetime.now():%Y-%m-%d %H:%M}'
    kinds = ['optimal', 'time limit, network', 'time limit, none', 'infeasible']
    L = [f'# SATURDAY run: MILP6 (eMILP) with W = {W_BOUND:g}, B = {B_BOUND:g}', '',
         f'*Written by `classification/run_saturday.py` on {stamp}.*', '',
         f'Same samples as THURSDAY. Each run: {TIME_LIMIT:g} s of CPU time (no wall-time cap), '
         f'1 thread, `--exact`; path-weight bound W = {W_BOUND:g}, path-bias bound B = {B_BOUND:g}, '
         f'no retries: a sample with no network within these bounds is reported as infeasible '
         f'(every k\' subproblem proven infeasible). Compared with THURSDAY\'s MILP6 '
         f'(W = {W_BOUND:g}, B = {REF_B:g}, up to 3 retries with the bounds x10).', '',
         '| K | run | ' + ' | '.join(kinds) + ' | fit | nonzeros (fit) | oos acc | median CPU s |',
         '|---|---|' + '---|' * (len(kinds) + 4)]
    paired, notes = [], []
    for N, K, n_exp in CASES:
        new, ref = load(N, K, 'MILP6'), load(N, K, 'MILP6', REF_TAG)
        if len(new) != n_exp:
            notes.append(f'- K = {K}: {len(new)} of {n_exp} runs; not reported yet.')
            continue
        if set(new) != set(ref):
            raise SystemExit(f'K={K}: SATURDAY and {REF_TAG} cover different samples')
        for name, d in ((f'{REF_TAG} (B = {REF_B:g})', ref), (f'{TAG} (B = {B_BOUND:g})', new)):
            g = list(d.values())
            fit = [r for r in g if r['fit'] == '1']
            oos = [float(r['oos_acc']) for r in g if r['oos_acc'] not in ('', None)]
            c = {k: sum(outcome(r) == k for r in g) for k in kinds}
            L.append(f'| {K} | {name} | ' + ' | '.join(str(c[k]) for k in kinds)
                     + f' | {len(fit)}/{len(g)} | '
                     + (f'{st.mean(float(r["spars"]) for r in fit):.2f}' if fit else '–') + ' | '
                     + (f'{st.mean(oos):.3f}' if oos else '–') + ' | '
                     + f'{st.median(float(r["cpu_seconds"]) for r in g):.0f} |')
        both = [s for s in new if new[s]['fit'] == '1' and ref[s]['fit'] == '1']
        sp = lambda d, s: float(d[s]['spars'])
        fewer = sum(sp(new, s) < sp(ref, s) for s in both)
        more = sum(sp(new, s) > sp(ref, s) for s in both)
        # with both proven optimal, B = 100 can only be as sparse or sparser (a looser bound)
        opt = [s for s in both if new[s]['status'] == 'Optimal' and ref[s]['status'] == 'Optimal']
        opt_fewer = sum(sp(new, s) < sp(ref, s) for s in opt)
        opt_more = [s for s in opt if sp(new, s) > sp(ref, s)]
        paired.append(f'| {K} | {len(both)} | {fewer} | {len(both) - fewer - more} | {more} | '
                      f'{len(opt)} | {opt_fewer} | {len(opt_more)} |')
        if opt_more:
            notes.append(f'- K = {K}: B = {B_BOUND:g} proven optimal with more nonzeros than '
                         f'B = {REF_B:g} proven optimal on {opt_more}: check (a looser bound '
                         'cannot make the optimum worse, unless B = 1 was reached after retries).')
    L += ['', f'**Paired, on the samples where both fit** (B = {B_BOUND:g} vs. B = {REF_B:g}):', '',
          '| K | both fit | B = 100 sparser | same | B = 100 denser | both optimal | '
          'of those, B = 100 sparser | of those, B = 100 denser |',
          '|---|---|---|---|---|---|---|---|'] + paired + ['']
    if notes:
        L += ['**Notes**', ''] + notes + ['']
    os.makedirs(BASE, exist_ok=True)
    path = os.path.join(BASE, f'report_{TAG}.md')
    with open(path, 'w', encoding='utf-8', newline='') as f:
        f.write('\n'.join(L) + '\n')
    log(f'report written: {path}')


STEPS = {'run': step_run, 'report': step_report}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--steps', nargs='+', choices=list(STEPS), default=list(STEPS))
    args = ap.parse_args()
    os.makedirs(BASE, exist_ok=True)
    for s in args.steps:
        STEPS[s]()
    log('done')


if __name__ == '__main__':
    main()
