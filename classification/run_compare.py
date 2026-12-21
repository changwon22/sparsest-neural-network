"""
Gradient vs. MILP comparison. For every dataset (the files in classification/data/ and the
scikit-learn datasets moons, circles, blobs), every N in --Ns and the first
--n_seeds seeds from --seed_start whose sample has no identical features with
opposite labels, run:
    milp_classification.py --exact          sparsest network fitting the labels exactly, for
                                            every formulation in --formulations (default MILP3,
                                            method "milp"; others are named after the formulation)
    train_classification.py --p <p>         reweighted l1 gradient, for every p in --ps
    train_classification.py --plain         plain gradient (no sparsity step), unless --no_plain
all with K = --K, one CPU thread per run, on the same samples.

Budget and stopping (defaults = experiment 7 protocol):
    every run has its own --cpu_budget seconds of CPU time (counted after loading the data);
    the MILP is stopped by a Gurobi callback on CPU time only (no wall-time cap unless
    --wall_limit is given; until 2026-12-09 the default was a 600 s wall cap);
    gradient runs keep their best iterate (checked every --eval_every epochs) and stop at
    epoch >= max(--stop_mult x e_best, e_best + --stop_patience), or at the budget.
(dataset, N) pairs that would leave fewer than --min_heldout rows outside the sample are skipped.

From Anaconda Prompt, in the repository folder:
    python classification\\run_compare.py
    python classification\\run_compare.py --out_dir classification\\results\\compare_<stamp>            (resume)
    python classification\\run_compare.py --out_dir classification\\results\\compare_<stamp> --status   (progress only)

Writes to --out_dir (default classification/results/compare_<date>_<time>/):
    seeds.csv     seeds used and skipped for conflicts, per dataset and N
    runs/         one .json / .log per run
    progress.log  one line per finished run, also shown on screen
    runs.csv      one row per finished run, appended as runs finish
    status.md     runs done / expected per dataset, N and method, rewritten after every run
    summary.md    tables per dataset, plus an overview (at the end)
Runs whose .json already exists are skipped. Use the same options when resuming.
--globalbounds adds GLOBAL to the tag and --refinedbounds adds REFINED.
"""
import argparse
import csv
import datetime
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from bound_options import add_bound_options, bound_flags, bound_mode, bound_tag  # noqa: E402
from train_classification import SKLEARN_DATASETS, available_data_files, conflict_groups, load_sample  # noqa: E402

TRAIN = os.path.join(SCRIPT_DIR, 'train_classification.py')
MILP = os.path.join(SCRIPT_DIR, 'milp_classification.py')
FIELDS = ['dataset', 'N', 'K', 'seed', 'method', 'formulation', 'train_acc', 'fit', 'spars', 'act', 'oos_acc',
          'full_acc', 'n_oos', 'mse', 'status', 'gap', 'stop_reason', 'best_epoch', 'stop_epoch',
          'cpu_seconds', 'best_cpu_seconds', 'milp_runtime', 'wall_seconds',
          'last_train_acc', 'last_spars', 'last_oos_acc', 'last_full_acc',
          'copied', 'copied_from']   # copied: 1 for a result copied from an earlier run (FRIDAY)
MIP_FORMULATIONS = ['MILP3', 'MILP4', 'MILP5a', 'MILP5b', 'MILP6', 'MILP2', 'MILP1', 'MINLP2',
                    'MINLP1']


def milp_method(f):
    """Method name of a MIP formulation: 'milp' for MILP3 (the default, as in experiments
    6, 8 and 9), the formulation's own name otherwise."""
    return 'milp' if f == 'MILP3' else f


def mip_formulation(m):
    """Formulation of a method, or None for gradient methods."""
    return 'MILP3' if m == 'milp' else m if m in MIP_FORMULATIONS else None


def gen_args():
    return argparse.Namespace(noise=0.0, factor=0.5, n_features=2, cluster_std=1.0,
                              n_total=1000, check_conflicts=False)


def pick_seeds(ds, N, start, n_seeds, max_tries):
    """First n_seeds seeds >= start whose N-point sample has no conflicting points."""
    used, skipped, s = [], [], start
    while len(used) < n_seeds and s < start + max_tries:
        x, y, *_ = load_sample(ds, N, s, scale=False, args=gen_args())
        (skipped if conflict_groups(x.numpy(), y.numpy().ravel()) else used).append(s)
        s += 1
    return used, skipped


def dataset_size(ds):
    if ds in SKLEARN_DATASETS:
        return gen_args().n_total
    *_, x_all, _, _ = load_sample(ds, 1, 0, scale=False, args=gen_args())
    return len(x_all)


def run_one(cmd, log_path):
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', KMP_DUPLICATE_LIB_OK='TRUE')
    start = time.time()
    with open(log_path, 'w', encoding='utf-8') as f:
        code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    return code, time.time() - start


def read_result(path, ds, N, K, seed, method, wall=None):
    with open(path) as f:
        r = json.load(f)
    row = dict(dataset=ds, N=N, K=K, seed=seed, method=method, n_oos=r.get('n_oos'),
               full_acc=r.get('full_acc'), oos_acc=r.get('oos_acc'),
               cpu_seconds=r.get('cpu_seconds'), wall_seconds=r.get('wall_seconds', wall))
    if mip_formulation(method):
        row.update(formulation=r.get('formulation') or r.get('args', {}).get('formulation'),
                   train_acc=r.get('acc'), spars=r.get('spars'), act=r.get('act'),
                   mse=r.get('mse'), status=r.get('status'), gap=r.get('gap'),
                   milp_runtime=r.get('runtime'), stop_reason=r.get('status'))
        if 'refined_bounds' in r:
            row['refined_heuristic'] = int(r['refined_bounds']['heuristic'])
    else:
        last = r.get('last') or {}
        h = r['history']
        row.update(last_train_acc=last.get('acc', h['acc'][-1]),
                   last_spars=last.get('spars', h['spars'][-1]),
                   last_oos_acc=last.get('oos_acc'), last_full_acc=last.get('full_acc'),
                   stop_reason=r.get('stop_reason', 'epochs'), stop_epoch=r.get('stop_epoch'),
                   status='done')
        b = r.get('best')
        if b:   # the reported result is the best iterate
            row.update(train_acc=b['acc'], spars=b['spars'], act=b['act'], mse=b['mse'],
                       full_acc=b['full_acc'], oos_acc=b['oos_acc'], best_epoch=b['epoch'],
                       best_cpu_seconds=b['cpu_seconds'])
        else:   # older runs: last iterate
            row.update(train_acc=h['acc'][-1], spars=h['spars'][-1], act=h['act'][-1],
                       mse=h['mse'][-1])
    row['fit'] = int(row['train_acc'] == 1.0) if row['train_acc'] is not None else 0
    row['copied'] = int(bool(r.get('copied')))
    row['copied_from'] = r.get('copied_from', '')
    return row


def fmt_mean(vals, f='.1f'):
    vals = [v for v in vals if v is not None and v != '']
    return format(statistics.mean(vals), f) if vals else '–'


def fmt_med(vals, f='.0f'):
    vals = [v for v in vals if v is not None and v != '']
    return format(statistics.median(vals), f) if vals else '–'


def write_status(path, jobs, done, failed, methods, t0, n_todo, n_finished):
    """Markdown grid of finished / expected runs per dataset, N and method."""
    exp, got = {}, {}
    for ds, N, s, m in jobs:
        exp[(ds, N, m)] = exp.get((ds, N, m), 0) + 1
        got[(ds, N, m)] = got.get((ds, N, m), 0) + ((ds, N, s, m) in done)
    datasets = list(dict.fromkeys(j[0] for j in jobs))
    Ns = sorted({j[1] for j in jobs})
    el = time.time() - t0
    eta = f'{el / n_finished * (n_todo - n_finished) / 60:.0f} min' if n_finished else '–'
    L = [f'# Status, {datetime.datetime.now():%Y-%m-%d %H:%M:%S}', '',
         f'**{len(done)} of {len(jobs)} runs done, {len(jobs) - len(done)} missing**'
         f' ({len(failed)} failed). This session: {n_finished} of {n_todo} finished, '
         f'elapsed {el / 60:.0f} min, ETA {eta}.', '',
         '| method | ' + ' | '.join(f'N={N}' for N in Ns) + ' | total |',
         '|---|' + '---|' * (len(Ns) + 1)]
    for m in methods:
        cells = []
        for N in Ns:
            e = sum(v for (d, n, mm), v in exp.items() if n == N and mm == m)
            g = sum(v for (d, n, mm), v in got.items() if n == N and mm == m)
            cells.append(f'{g}/{e}')
        e = sum(v for (d, n, mm), v in exp.items() if mm == m)
        g = sum(v for (d, n, mm), v in got.items() if mm == m)
        L.append(f'| {m} | ' + ' | '.join(cells) + f' | {g}/{e} |')
    L += ['', '## By dataset (done/expected; "done" = complete)', '',
          '| dataset | N | ' + ' | '.join(methods) + ' |', '|---|---|' + '---|' * len(methods)]
    for ds in datasets:
        for N in Ns:
            if (ds, N, methods[0]) not in exp:
                continue
            cells = []
            for m in methods:
                e, g = exp.get((ds, N, m), 0), got.get((ds, N, m), 0)
                cells.append('done' if g == e else f'{g}/{e}')
            L.append(f'| {ds} | {N} | ' + ' | '.join(cells) + ' |')
    if failed:
        L += ['', '## Failed', ''] + [f'- {f}' for f in sorted(failed)]
    write_text_robust(path, '\n'.join(L) + '\n')


def write_text_robust(path, text, tries=5):
    """Write a file that others may be reading: via a temporary file, retrying if the
    target is locked (OneDrive sync, an editor), then directly. Never raises: a progress
    file that cannot be updated must not stop the experiment's logging."""
    tmp = path + '.tmp'
    for k in range(tries):
        try:
            with open(tmp, 'w', encoding='utf-8', newline='') as f:
                f.write(text)
            os.replace(tmp, path)
            return True
        except OSError:
            time.sleep(0.2 * (k + 1))
    try:
        with open(path, 'w', encoding='utf-8', newline='') as f:
            f.write(text)
        return True
    except OSError as e:
        print(f'warning: could not update {path}: {e}', flush=True)
        return False


def summarize(rows, methods, Ns, out_dir, seeds_info, skipped_pairs, args):
    by = {}
    for r in rows:
        by.setdefault((r['dataset'], r['N'], r['method']), []).append(r)
    datasets = list(dict.fromkeys(r['dataset'] for r in rows))
    L = ['# Gradient vs. MILP', '',
         f'K = {args.K}; {args.n_seeds} conflict-free seeds from {args.seed_start} per dataset and N. '
         f'Each run: {args.cpu_budget:g} s of CPU time, 1 thread. '
         f'MILP = `milp_classification.py --exact` ('
         f'{"no wall cap" if args.wall_limit is None else f"wall cap {args.wall_limit:g} s"}). '
         f'Gradient = `train_classification.py`, best iterate checked every {args.eval_every} '
         f'epochs, stop at epoch >= max({args.stop_mult:g} x e_best, e_best + {args.stop_patience}); '
         f'plain = no sparsity step.', '',
         '- **fit**: runs with training accuracy 1 (gradient: best iterate).',
         '- **spars**: nonzero weights, mean over all runs; **spars (fit)**: over fitted runs only.',
         '- **oos acc**: mean accuracy on the rows outside the training sample (the main '
         'generalization measure); **whole acc**: on all rows, training rows included.',
         '- **CPU s**: median CPU time; for the MILP also runs proven optimal (**opt**); for '
         'gradient, runs stopped by the rule / by the budget (**stop**).']
    if args.globalbounds:
        L.append('- MIP uses per-sample global bounds and indicator constraints, with no retries.')
    if args.refinedbounds:
        heuristic = sum(r.get('refined_heuristic', 0) for r in rows)
        L.append('- MIP uses refined bounds and indicator constraints, with no retries. '
                 f'The CSV flags {heuristic} MIP run{"s" if heuristic != 1 else ""} outside '
                 'the interpolation guarantee as heuristic. Optimality applies within the model bounds.')
    if skipped_pairs:
        L.append('- Skipped (fewer than %d rows outside the sample): %s.' % (
            args.min_heldout, ', '.join(f'{d} N={n}' for d, n in skipped_pairs)))
    L += ['', '## Overview across datasets', '',
          '| N | method | fit | spars (fit) | oos acc | oos acc (fit) | whole acc | CPU s | opt / stop |',
          '|---|---|---|---|---|---|---|---|---|']

    def stop_cell(m, g):
        if mip_formulation(m):
            return f'{sum(r["status"] == "Optimal" for r in g)}/{len(g)} opt'
        return (f'{sum(r["stop_reason"] == "rule" for r in g)} rule / '
                f'{sum(r["stop_reason"] == "budget" for r in g)} budget')

    for N in Ns:
        for m in methods:
            g = [r for r in rows if r['N'] == N and r['method'] == m]
            if g:
                L.append(f'| {N} | {m} | {sum(r["fit"] for r in g)}/{len(g)} | '
                         f'{fmt_mean([r["spars"] for r in g if r["fit"]])} | '
                         f'{fmt_mean([r["oos_acc"] for r in g], ".3f")} | '
                         f'{fmt_mean([r["oos_acc"] for r in g if r["fit"]], ".3f")} | '
                         f'{fmt_mean([r["full_acc"] for r in g], ".3f")} | '
                         f'{fmt_med([r["cpu_seconds"] for r in g])} | {stop_cell(m, g)} |')
    for ds in datasets:
        L += ['', f'## {ds}', '']
        for N in Ns:
            if (ds, N) not in seeds_info:
                continue
            used, skipped = seeds_info[(ds, N)]
            L.append(f'N = {N}: seeds {", ".join(map(str, used))}'
                     f'{"; skipped for conflicts: " + ", ".join(map(str, skipped)) if skipped else ""}')
            L.append('')
        L += ['| N | method | fit | spars | spars (fit) | act | oos acc | whole acc | CPU s | opt / stop |',
              '|---|---|---|---|---|---|---|---|---|---|']
        for N in Ns:
            for m in methods:
                g = by.get((ds, N, m), [])
                if g:
                    L.append(f'| {N} | {m} | {sum(r["fit"] for r in g)}/{len(g)} | '
                             f'{fmt_mean([r["spars"] for r in g])} | '
                             f'{fmt_mean([r["spars"] for r in g if r["fit"]])} | '
                             f'{fmt_mean([r["act"] for r in g])} | '
                             f'{fmt_mean([r["oos_acc"] for r in g], ".3f")} | '
                             f'{fmt_mean([r["full_acc"] for r in g], ".3f")} | '
                             f'{fmt_med([r["cpu_seconds"] for r in g])} | {stop_cell(m, g)} |')
    sfx = f'_{args.tag}' if getattr(args, 'tag', '') else ''
    write_text_robust(os.path.join(out_dir, f'summary{sfx}.md'), '\n'.join(L) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--datasets', nargs='+', default=None,
                    help='default: every file in classification/data/ plus moons, circles, blobs')
    ap.add_argument('--Ns', type=int, nargs='+', default=[10, 20])
    ap.add_argument('--K', type=int, default=5)
    ap.add_argument('--ps', type=float, nargs='*', default=[1.0, 0.7, 0.4, 0.1],
                    help='gradient p values; give --ps with no values for no sparse gradient runs')
    ap.add_argument('--no_plain', action='store_true', help='do not run plain gradient')
    ap.add_argument('--no_milp', action='store_true', help='do not run any MIP formulation')
    ap.add_argument('--formulations', nargs='+', default=['MILP3'], choices=MIP_FORMULATIONS,
                    help='MIP formulations to run (default MILP3, method "milp"; the others '
                         'are named after the formulation)')
    ap.add_argument('--seed_start', type=int, default=20)
    ap.add_argument('--n_seeds', type=int, default=5)
    ap.add_argument('--max_seed_tries', type=int, default=200,
                    help='give up looking for conflict-free seeds after this many (default 200)')
    ap.add_argument('--min_heldout', type=int, default=5,
                    help='skip (dataset, N) leaving fewer rows outside the sample (default 5)')
    ap.add_argument('--cpu_budget', type=float, default=300.0,
                    help='CPU seconds per run, every method (default 300)')
    ap.add_argument('--wall_limit', type=float, default=None,
                    help='optional MILP wall-time cap in seconds (default: none, CPU budget only)')
    ap.add_argument('--eval_every', type=int, default=100,
                    help='gradient: check for a new best iterate every this many epochs (default 100)')
    ap.add_argument('--stop_mult', type=float, default=3.0)
    ap.add_argument('--stop_patience', type=int, default=30000)
    ap.add_argument('--max_epochs', type=int, default=10_000_000,
                    help='gradient epoch cap, a safety net (default 10,000,000)')
    ap.add_argument('--log_every', type=int, default=1000,
                    help='gradient history interval (default 1000)')
    ap.add_argument('--w_bound', type=float, default=1.0,
                    help='MIP: bound on each |path weight| |v_k w_kj| in the first attempt '
                         '(retries multiply it by 10; default 1)')
    ap.add_argument('--b_bound', type=float, default=1.0,
                    help='MIP: bound on each |path bias| |v_k b_k| in the first attempt (default 1)')
    ap.add_argument('--retries', type=int, default=3,
                    help='MIP: if no solution is found, retry this many times with the bounds x10 '
                         '(default 3, as milp_classification.py; 0 keeps the bounds and reports '
                         'the run as it ended, e.g. infeasible; ignored with --globalbounds / '
                         '--refinedbounds, which never retry)')
    add_bound_options(ap)
    ap.add_argument('--tag', default='',
                    help='label appended to every file name written (run files, runs.csv, '
                         'status.md, ...), e.g. THURSDAY -> runs_THURSDAY.csv; default none')
    ap.add_argument('--jobs', type=int, default=12, help='runs in parallel (default 12)')
    ap.add_argument('--out_dir', default=None)
    ap.add_argument('--status', action='store_true',
                    help='only write and print status.md for --out_dir, run nothing')
    args = ap.parse_args()
    mode = bound_mode(args)
    args.tag = bound_tag(args.tag, mode)
    bounds = bound_flags(mode, args.w_bound, args.b_bound)
    fields = FIELDS + (['refined_heuristic'] if args.refinedbounds else [])

    datasets = args.datasets or (available_data_files() + list(SKLEARN_DATASETS))
    if args.out_dir is None:
        if args.status:
            ap.error('--status needs --out_dir')
        args.out_dir = os.path.join(SCRIPT_DIR, 'results',
                                    f'compare_{datetime.datetime.now():%Y%m%d_%H%M%S}')
    runs_dir = os.path.join(args.out_dir, 'runs')
    os.makedirs(runs_dir, exist_ok=True)
    sfx = f'_{args.tag}' if args.tag else ''     # appended to every file name written

    # (dataset, N) pairs and conflict-free seeds
    skipped_pairs, seeds_info = [], {}
    for ds in datasets:
        size = dataset_size(ds)
        for N in args.Ns:
            if size - N < args.min_heldout:
                skipped_pairs.append((ds, N))
            else:
                seeds_info[(ds, N)] = pick_seeds(ds, N, args.seed_start, args.n_seeds,
                                                 args.max_seed_tries)
    methods = ([] if args.no_milp else [milp_method(f) for f in args.formulations]) + [f'p={p:g}' for p in args.ps] \
        + ([] if args.no_plain else ['plain'])
    jobs = []   # MILP first: they have the most variable run times
    for m in methods:
        for ds in datasets:
            for N in args.Ns:
                for s in seeds_info.get((ds, N), ([], []))[0]:
                    jobs.append((ds, N, s, m))

    def base(ds, N, s, m):
        return os.path.join(runs_dir, f'{ds}_N{N}_s{s}_{m.replace("=", "")}{sfx}')

    done = {j for j in jobs if os.path.exists(base(*j) + '.json')}
    status_path = os.path.join(args.out_dir, f'status{sfx}.md')
    t0 = time.time()
    if args.status:
        write_status(status_path, jobs, done, [], methods, t0, 0, 0)
        with open(status_path, encoding='utf-8') as f:
            print(f.read())
        return

    with open(os.path.join(args.out_dir, f'seeds{sfx}.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'N', 'seeds_used', 'seeds_skipped'])
        for (ds, N), (used, skipped) in seeds_info.items():
            w.writerow([ds, N, ' '.join(map(str, used)), ' '.join(map(str, skipped))])
        for ds, N in skipped_pairs:
            w.writerow([ds, N, '', f'pair skipped: fewer than {args.min_heldout} held-out rows'])

    log = open(os.path.join(args.out_dir, f'progress{sfx}.log'), 'a', encoding='utf-8')
    lock = threading.Lock()

    def emit(line):
        with lock:
            print(line, flush=True)
            try:
                log.write(line + '\n')
                log.flush()
            except OSError:
                pass

    # runs.csv: rewritten from the finished runs, then appended to as runs finish
    csv_path = os.path.join(args.out_dir, f'runs{sfx}.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for j in jobs:
            if j in done:
                w.writerow(read_result(base(*j) + '.json', j[0], j[1], args.K, j[2], j[3]))

    todo = [j for j in jobs if j not in done]
    emit(f'compare started {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n'
         f'datasets ({len(datasets)}): {", ".join(datasets)}\n'
         f'N: {args.Ns}  K: {args.K}  methods: {", ".join(methods)}\n'
         f'budget: {args.cpu_budget:g} s CPU per run ('
         f'{"no MILP wall cap" if args.wall_limit is None else f"MILP wall cap {args.wall_limit:g} s"}); gradient '
         f'stop at epoch >= max({args.stop_mult:g} x e_best, e_best + {args.stop_patience}), '
         f'checked every {args.eval_every} epochs\n'
         f'runs: {len(jobs)} total, {len(done)} already done, {len(todo)} to run, '
         f'{args.jobs} in parallel\n'
         + (f'pairs skipped (fewer than {args.min_heldout} held-out rows): '
            + ', '.join(f'{d} N={n}' for d, n in skipped_pairs) + '\n' if skipped_pairs else '')
         + 'seeds skipped for conflicts: '
         + (', '.join(f'{ds} N={N}: {len(sk)}' for (ds, N), (u, sk) in seeds_info.items() if sk) or 'none')
         + ''.join(f'\nWARNING: only {len(u)} conflict-free seeds for {ds} N={N}'
                   for (ds, N), (u, sk) in seeds_info.items() if len(u) < args.n_seeds)
         + f'\noutput: {os.path.abspath(args.out_dir)}\n'
         f'progress: {status_path}')

    failed = []
    write_status(status_path, jobs, done, failed, methods, t0, len(todo), 0)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futs = {}
        for j in todo:
            ds, N, s, m = j
            b = base(*j)
            common = ['--data', ds, '--N', str(N), '--K', str(args.K), '--seed', str(s), '--out', b + '.json']
            if mip_formulation(m):
                cmd = [sys.executable, '-u', MILP, *common, '--exact', '--threads', '1',
                       '--formulation', mip_formulation(m),
                       '--time_limit', str(args.cpu_budget), '--cpu_time', *bounds,
                       '--retries', str(args.retries),
                       *(['--wall_limit', str(args.wall_limit)] if args.wall_limit is not None
                         else [])]
            else:
                cmd = [sys.executable, '-u', TRAIN, *common,
                       *(['--plain'] if m == 'plain' else ['--p', m[2:]]),
                       '--threads', '1', '--epochs', str(args.max_epochs),
                       '--eval_every', str(args.eval_every), '--cpu_budget', str(args.cpu_budget),
                       '--stop_mult', str(args.stop_mult), '--stop_patience', str(args.stop_patience),
                       '--log_every', str(args.log_every)]
            futs[pool.submit(run_one, cmd, b + '.log')] = j
        for i, fut in enumerate(as_completed(futs), 1):
            # any error while logging one run is reported and skipped, never fatal:
            # an exception here would end this loop while the pool keeps running silently
            try:
                j = futs[fut]
                code, sec = fut.result()
                el = time.time() - t0
                tag = f'[{len(done) + 1}/{len(jobs)}] {os.path.basename(base(*j))}'
                if code != 0 or not os.path.exists(base(*j) + '.json'):
                    failed.append(f'{os.path.basename(base(*j))} (exit {code})')
                    emit(f'[failed] {os.path.basename(base(*j))}: exit {code}, see its .log')
                else:
                    done.add(j)
                    r = read_result(base(*j) + '.json', j[0], j[1], args.K, j[2], j[3], sec)
                    try:
                        with lock, open(csv_path, 'a', newline='', encoding='utf-8') as f:
                            csv.DictWriter(f, fields).writerow(r)
                    except OSError as e:
                        emit(f'warning: could not append to runs.csv ({e}); it is rebuilt at the end')
                    stop = (f'{r["status"]}' if mip_formulation(j[3])
                            else f'{r["stop_reason"]} at {r["stop_epoch"]} (best {r["best_epoch"]})')
                    if r.get('refined_heuristic'):
                        stop += ' (heuristic bounds)'
                    cpu = f'{r["cpu_seconds"]:.0f}' if r['cpu_seconds'] is not None else '?'
                    oos = f'{r["oos_acc"]:.3f}' if r['oos_acc'] is not None else '–'
                    emit(f'{tag}: fit={r["fit"]} spars={r["spars"]} oos acc={oos} | {stop}, CPU {cpu} s | '
                         f'elapsed {el / 60:.0f} min, ETA {el / i * (len(todo) - i) / 60:.0f} min')
                write_status(status_path, jobs, done, failed, methods, t0, len(todo), i)
            except Exception as e:   # noqa: BLE001
                emit(f'warning: logging error after a finished run: {e!r}')

    rows = [read_result(base(*j) + '.json', j[0], j[1], args.K, j[2], j[3])
            for j in jobs if j in done]
    import io
    buf = io.StringIO(newline='')
    w = csv.DictWriter(buf, fields)
    w.writeheader()
    w.writerows(rows)
    write_text_robust(csv_path, buf.getvalue())   # final, in job order
    if rows:
        summarize(rows, methods, args.Ns, args.out_dir, seeds_info, skipped_pairs, args)
    emit(f'finished {datetime.datetime.now():%Y-%m-%d %H:%M:%S}: {len(rows)} of {len(jobs)} runs have results'
         f'{f", {len(failed)} failed" if failed else ""}. Summary: {os.path.join(args.out_dir, f"summary{sfx}.md")}')
    log.close()


if __name__ == '__main__':
    main()
