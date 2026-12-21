"""TEMPORARY driver for the FRIDAY run: the gradient methods (plain and p = 1, 0.7, 0.4, 0.1) on
the samples of experiments 8 and 9 at N = 10, with K = 5 and K = 10, and a budget of

    900 s of CPU time per training run (300 s in experiments 8 and 9), 1 thread;
    stopping rule unchanged: stop at epoch >= max(3 e_best, e_best + 30 000), checked every
    100 epochs, best iterate kept.

Copies instead of reruns. The stopping rule does not depend on the budget, and training is
deterministic (checked 2026-12-11: 20 rule-stopped runs, 2 per method and K, rerun at 300 s with
the original command, were identical in every result field, weights included; only CPU
timestamps differed). A run that the rule stopped before 300 s therefore stops at the same epoch
with the same result at 900 s. Those runs are COPIED from experiments 8 and 9, not rerun: each
copy is the original JSON plus "copied": true and "copied_from": <original file>, and its row in
runs_FRIDAY.csv has copied = 1. Its args (cpu_budget 300) and CPU times are the original ones.
Only the runs that the 300 s budget stopped are run again, from epoch 0, with 900 s.

Nothing already recorded is touched: everything goes to classification/results/CPAIOR/FRIDAY/ and every file
written carries "FRIDAY" in its name:

    classification/results/CPAIOR/FRIDAY/compare_FRIDAY_N10_K{K}/     runs_FRIDAY.csv, status_FRIDAY.md,
        progress_FRIDAY.log, seeds_FRIDAY.csv, summary_FRIDAY.md,
        runs/<dataset>_N10_s<seed>_<method>_FRIDAY.json / .log
    classification/results/CPAIOR/FRIDAY/report_FRIDAY.md                 tables, 300 s vs. 900 s
    classification/results/CPAIOR/FRIDAY/run_FRIDAY_console.txt           this script's log (if started as below)

Steps (all by default, in this order; each can be run alone with --steps):
  copy     copy the rule-stopped runs of experiments 8 and 9 (skips copies already made)
  run      run_compare.py for each case: runs only what has no result yet (resumable)
  select   after the reruns of interrupted runs (2026-12-12): keep, per sample, the version with
           the higher stop epoch (see step_select); only needed when interrupted_backup/ exists
  report   report_FRIDAY.md

One terminal command, from the repository root, in PowerShell (runs detached):

    Start-Process C:\\ProgramData\\anaconda3\\python.exe -ArgumentList 'classification\\run_friday.py' -RedirectStandardOutput classification\\results\\CPAIOR\\FRIDAY\\run_FRIDAY_console.txt -WindowStyle Hidden
"""
import argparse
import csv
import datetime
import json
import os
import shutil
import statistics as st
import subprocess
import sys

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)
RESULTS = os.path.join(SRC, 'results')

# ── settings of the FRIDAY run ───────────────────────────────────────────────
TAG = 'FRIDAY'
PS = [1.0, 0.7, 0.4, 0.1]
METHODS = [f'p={p:g}' for p in PS] + ['plain']
N = 10
# (K, expected runs per method, folder of the 300 s runs: experiment 8 / 9)
CASES = [(5, 115, 'compare_20261205_134728'), (10, 115, 'compare_20261206_040848_K10')]
TIME_LIMIT = 900.0
JOBS = 12
# results of the CPAIOR runs live in classification/results/CPAIOR/ (moved there from classification/results/ on
# 2026-12-12; paths written inside older result files still name the old location). The
# "copied_from" paths of copied runs are relative to classification/results and point at experiments 8/9,
# which did not move.
GROUP = 'CPAIOR'
BASE = os.path.join(RESULTS, GROUP, TAG)              # classification/results/CPAIOR/FRIDAY


def folder(K):
    return os.path.join(BASE, f'compare_{TAG}_N{N}_K{K}')


def log(msg):
    print(f'[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}', flush=True)


def stem(ds, seed, m):
    return f'{ds}_N{N}_s{seed}_{m.replace("=", "")}'


def old_rows(src):
    with open(os.path.join(RESULTS, src, 'runs.csv'), encoding='utf-8') as f:
        return [r for r in csv.DictReader(f) if r['N'] == str(N) and r['method'] in METHODS]


def n_done(K):
    d = os.path.join(folder(K), 'runs')
    return len([p for p in os.listdir(d) if p.endswith(f'_{TAG}.json')]) if os.path.isdir(d) else 0


# ── steps ─────────────────────────────────────────────────────────────────────
def step_copy():
    for K, n_exp, src in CASES:
        rows = old_rows(src)
        if len(rows) != n_exp * len(METHODS):
            raise SystemExit(f'K={K}: {len(rows)} gradient runs in {src}, expected {n_exp * len(METHODS)}')
        runs = os.path.join(folder(K), 'runs')
        os.makedirs(runs, exist_ok=True)
        n_new = n_had = n_rerun = 0
        for r in rows:
            if r['stop_reason'] != 'rule':
                n_rerun += 1
                continue
            s = stem(r['dataset'], r['seed'], r['method'])
            out = os.path.join(runs, f'{s}_{TAG}.json')
            if os.path.exists(out):
                n_had += 1
                continue
            orig = os.path.join(RESULTS, src, 'runs', s + '.json')
            with open(orig) as f:
                j = json.load(f)
            j['copied'] = True
            j['copied_from'] = os.path.relpath(orig, RESULTS).replace('\\', '/')
            with open(out, 'w') as f:
                json.dump(j, f, indent=1)
            if os.path.exists(orig[:-5] + '.log'):
                shutil.copyfile(orig[:-5] + '.log', out[:-5] + '.log')
            n_new += 1
        log(f'K={K}: copied {n_new} rule-stopped runs ({n_had} already copied); '
            f'{n_rerun} budget-stopped runs to rerun at {TIME_LIMIT:g} s')


def step_run():
    for K, n_exp, _ in CASES:
        total = n_exp * len(METHODS)
        done = n_done(K)
        if done >= total:
            log(f'K={K}: all {total} runs have results')
            continue
        log(f'K={K}: running ({done} of {total} have results) into {folder(K)}')
        cmd = [sys.executable, os.path.join(SRC, 'run_compare.py'), '--Ns', str(N), '--K', str(K),
               '--no_milp', '--ps', *[f'{p:g}' for p in PS],
               '--cpu_budget', str(TIME_LIMIT), '--tag', TAG, '--jobs', str(JOBS),
               '--out_dir', folder(K)]
        code = subprocess.call(cmd)
        done = n_done(K)
        log(f'K={K}: run_compare exited with {code}; {done} of {total} runs have results')
        if done < total:
            raise SystemExit(f'K={K}: {total - done} runs missing; rerun this script to resume')


def step_select(Ks=None):
    """Runs rerun after standby/throttling (2026-12-12): the earlier result is in
    interrupted_backup/. Training is deterministic, so two runs of one sample follow the same
    trajectory and differ only in where they stopped; the one with the higher stop epoch got
    closer to a full-speed 900 s run (a rule stop is final and always has the higher epoch). Keep
    that one in runs/; the other goes to interrupted_backup/superseded/. Then rebuild
    runs_FRIDAY.csv (run_compare.py with every run done only rewrites the CSV)."""
    for K, _, _ in CASES:
        if Ks and K not in Ks:
            continue
        d = folder(K)
        bk_dir = os.path.join(d, 'interrupted_backup')
        sup = os.path.join(bk_dir, 'superseded')
        n_keep_new = n_keep_old = 0
        for f in sorted(os.listdir(bk_dir)) if os.path.isdir(bk_dir) else []:
            if not f.endswith(f'_{TAG}.json'):
                continue
            old_p, new_p = os.path.join(bk_dir, f), os.path.join(d, 'runs', f)
            if not os.path.exists(new_p):
                raise SystemExit(f'K={K}: rerun of {f} missing; run the "run" step first')
            with open(old_p) as fo, open(new_p) as fn:
                o, n = json.load(fo), json.load(fn)
            keep_old = o['stop_epoch'] > n['stop_epoch']
            kept, other = (o, n) if keep_old else (n, o)
            kept['rerun_selection'] = (
                f"kept the {'first run' if keep_old else 'rerun'} (stop epoch {kept['stop_epoch']}, "
                f"{kept['stop_reason']}) over the {'rerun' if keep_old else 'first run'} (stop epoch "
                f"{other['stop_epoch']}, {other['stop_reason']}); the other is in "
                f"interrupted_backup/superseded/")
            os.makedirs(sup, exist_ok=True)
            for ext in ('.json', '.log'):
                src_old, src_new = old_p[:-5] + ext, new_p[:-5] + ext
                if keep_old:     # rerun -> superseded, first run -> runs/
                    if os.path.exists(src_new):
                        shutil.move(src_new, os.path.join(sup, os.path.basename(src_new)))
                    if os.path.exists(src_old):
                        shutil.move(src_old, src_new)
                else:            # first run -> superseded
                    if os.path.exists(src_old):
                        shutil.move(src_old, os.path.join(sup, os.path.basename(src_old)))
            with open(new_p, 'w') as fk:
                json.dump(kept, fk, indent=1)
            n_keep_old += keep_old
            n_keep_new += not keep_old
        log(f'K={K}: kept {n_keep_new} reruns and {n_keep_old} first runs (more epochs)')
        cmd = [sys.executable, os.path.join(SRC, 'run_compare.py'), '--Ns', str(N), '--K', str(K),
               '--no_milp', '--ps', *[f'{p:g}' for p in PS],
               '--cpu_budget', str(TIME_LIMIT), '--tag', TAG, '--out_dir', d]
        subprocess.call(cmd, stdout=subprocess.DEVNULL)
        log(f'K={K}: runs_{TAG}.csv rebuilt')


def fmt(x, f):
    return format(x, f) if x is not None else '–'


def step_report():
    stamp = f'{datetime.datetime.now():%Y-%m-%d %H:%M}'
    L = [f'# FRIDAY run: gradient methods, {TIME_LIMIT:g} s CPU per training', '',
         f'*Written by `classification/run_friday.py` on {stamp}.*', '',
         f'Same samples as experiments 8 (K = 5) and 9 (K = 10), N = {N}. Stopping rule unchanged '
         '(stop at epoch ≥ max(3·e_best, e_best + 30 000), checked every 100 epochs; best iterate). '
         f'Runs stopped by the rule within 300 s are **copies** of the experiment 8/9 results '
         f'(`copied` = 1), not new runs; the runs stopped by the 300 s budget were rerun with '
         f'{TIME_LIMIT:g} s.', '',
         '| K | method | fit | spars (fit) | oos acc | CPU s (median) | rule / budget stops | copied / new |',
         '|---|---|---|---|---|---|---|---|']
    C = ['| K | method | reruns | fit 300 s → 900 s | spars (fit both) 300 s → 900 s | sparser / same / denser '
         '| oos acc 300 s → 900 s | rule / budget stops at 900 s |',
         '|---|---|---|---|---|---|---|---|']
    notes = []
    for K, n_exp, src in CASES:
        p = os.path.join(folder(K), f'runs_{TAG}.csv')
        if not os.path.exists(p):
            notes.append(f'- K = {K}: no results yet.')
            continue
        with open(p, encoding='utf-8') as f:
            new = {(r['dataset'], r['seed'], r['method']): r for r in csv.DictReader(f)}
        old = {(r['dataset'], r['seed'], r['method']): r for r in old_rows(src)}
        if len(new) != n_exp * len(METHODS):
            notes.append(f'- K = {K}: {len(new)} of {n_exp * len(METHODS)} runs; not reported yet.')
            continue
        for m in METHODS:
            g = [r for k, r in new.items() if k[2] == m]
            fit = [r for r in g if r['fit'] == '1']
            sp = [float(r['spars']) for r in fit]
            oos = [float(r['oos_acc']) for r in g if r['oos_acc'] not in ('', None)]
            L.append(f"| {K} | {m} | {len(fit)}/{len(g)} | {fmt(st.mean(sp) if sp else None, '.1f')} | "
                     f"{fmt(st.mean(oos) if oos else None, '.3f')} | "
                     f"{st.median(float(r['cpu_seconds']) for r in g):.0f} | "
                     f"{sum(r['stop_reason'] == 'rule' for r in g)} / "
                     f"{sum(r['stop_reason'] == 'budget' for r in g)} | "
                     f"{sum(r['copied'] == '1' for r in g)} / {sum(r['copied'] != '1' for r in g)} |")
            # the reruns: same sample, 300 s vs. 900 s
            ks = [k for k, r in new.items() if k[2] == m and r['copied'] != '1']
            if not ks:
                continue
            o = [old[k] for k in ks]
            n_ = [new[k] for k in ks]
            both = [(a, b) for a, b in zip(o, n_) if a['fit'] == '1' and b['fit'] == '1']
            so = [float(a['spars']) for a, b in both]
            sn = [float(b['spars']) for a, b in both]
            oo = [float(r['oos_acc']) for r in o]
            on = [float(r['oos_acc']) for r in n_]
            C.append(f"| {K} | {m} | {len(ks)} | {sum(r['fit'] == '1' for r in o)} → "
                     f"{sum(r['fit'] == '1' for r in n_)} | "
                     f"{fmt(st.mean(so) if so else None, '.1f')} → {fmt(st.mean(sn) if sn else None, '.1f')} | "
                     f"{sum(b < a for a, b in zip(so, sn))} / {sum(b == a for a, b in zip(so, sn))} / "
                     f"{sum(b > a for a, b in zip(so, sn))} | "
                     f"{st.mean(oo):.3f} → {st.mean(on):.3f} | "
                     f"{sum(r['stop_reason'] == 'rule' for r in n_)} / "
                     f"{sum(r['stop_reason'] == 'budget' for r in n_)} |")
    L += ['', '## The rerun runs: 300 s (experiments 8/9) vs. 900 s (FRIDAY), same samples', ''] + C
    if notes:
        L += ['', '**Notes**', ''] + notes
    os.makedirs(BASE, exist_ok=True)
    path = os.path.join(BASE, f'report_{TAG}.md')
    with open(path, 'w', encoding='utf-8', newline='') as f:
        f.write('\n'.join(L) + '\n')
    log(f'report written: {path}')


STEPS = {'copy': step_copy, 'run': step_run, 'select': step_select, 'report': step_report}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--steps', nargs='+', choices=list(STEPS), default=list(STEPS))
    ap.add_argument('--K', type=int, nargs='+', default=None, help='select step: only these K')
    args = ap.parse_args()
    os.makedirs(BASE, exist_ok=True)
    for s in args.steps:
        STEPS[s](args.K) if s == 'select' else STEPS[s]()
    log('done')


if __name__ == '__main__':
    main()
