"""
Runs the experiments of the paper. For every dataset (the files in classification/data/ and the
scikit-learn datasets moons, circles, blobs) and the first N_SEEDS seeds from SEED_START whose
N-row sample has no identical features with opposite labels, run with K = --K and one CPU thread:
    milp_classification.py       for every formulation in --formulations (MINLP1, MILP1, MILP6)
    train_classification.py      --p <p> for every p in --ps, and --plain unless --no_plain
Every run has its own --cpu_budget seconds of CPU time, counted after loading the data.

The paper's three runs (see CPAIOR_RUNS.md), each for --K 5 and --K 10:
    THURSDAY  --formulations MINLP1 MILP1 --ps --no_plain --w_bound 10 --b_bound 1 --retries 3
    SATURDAY  --formulations MILP6 --ps --no_plain --w_bound 10 --b_bound 100 --retries 0
    FRIDAY    --no_milp --ps 1 0.7 0.4 0.1

Writes to --out_dir:
    seeds_<tag>.csv    seeds used and skipped for conflicts, per dataset
    runs/              one .json / .log per run
    runs_<tag>.csv     one row per finished run
    progress_<tag>.log one line per finished run, also shown on screen
Runs whose .json already exists are skipped, so an interrupted call can be resumed with the
same options.
"""
import argparse
import csv
import datetime
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from train_classification import SKLEARN_DATASETS, available_data_files, conflict_groups, load_sample  # noqa: E402

TRAIN = os.path.join(SCRIPT_DIR, 'train_classification.py')
MILP = os.path.join(SCRIPT_DIR, 'milp_classification.py')
N = 10                       # training rows per sample
SEED_START, N_SEEDS = 20, 5  # first N_SEEDS conflict-free seeds from SEED_START
MAX_SEED_TRIES = 200
MIN_HELDOUT = 5              # skip datasets that would leave fewer rows outside the sample
FIELDS = ['dataset', 'N', 'K', 'seed', 'method', 'formulation', 'train_acc', 'fit', 'spars', 'act', 'oos_acc',
          'full_acc', 'n_oos', 'mse', 'status', 'gap', 'stop_reason', 'best_epoch', 'stop_epoch',
          'cpu_seconds', 'best_cpu_seconds', 'milp_runtime', 'wall_seconds',
          'last_train_acc', 'last_spars', 'last_oos_acc', 'last_full_acc',
          'copied', 'copied_from']   # copied: 1 for a result copied from an earlier run (FRIDAY)
MIP_FORMULATIONS = ['MINLP1', 'MILP1', 'MILP6']


def pick_seeds(ds):
    """First N_SEEDS seeds >= SEED_START whose N-row sample has no conflicting points."""
    used, skipped, s = [], [], SEED_START
    while len(used) < N_SEEDS and s < SEED_START + MAX_SEED_TRIES:
        x, y, *_ = load_sample(ds, N, s, scale=False)
        (skipped if conflict_groups(x.numpy(), y.numpy().ravel()) else used).append(s)
        s += 1
    return used, skipped


def dataset_size(ds):
    _, _, _, x_all, _, _ = load_sample(ds, 1, 0, scale=False)
    return len(x_all)


def run_one(cmd, log_path):
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', KMP_DUPLICATE_LIB_OK='TRUE')
    start = time.time()
    with open(log_path, 'w', encoding='utf-8') as f:
        code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    return code, time.time() - start


def read_result(path, ds, K, seed, method, wall=None):
    with open(path) as f:
        r = json.load(f)
    row = dict(dataset=ds, N=N, K=K, seed=seed, method=method, n_oos=r.get('n_oos'),
               full_acc=r.get('full_acc'), oos_acc=r.get('oos_acc'),
               cpu_seconds=r.get('cpu_seconds'), wall_seconds=r.get('wall_seconds', wall))
    if method in MIP_FORMULATIONS:
        row.update(formulation=r.get('formulation'), train_acc=r.get('acc'), spars=r.get('spars'),
                   act=r.get('act'), mse=r.get('mse'), status=r.get('status'), gap=r.get('gap'),
                   milp_runtime=r.get('runtime'), stop_reason=r.get('status'))
    else:
        last, b = r['last'], r['best']
        row.update(last_train_acc=last['acc'], last_spars=last['spars'],
                   last_oos_acc=last['oos_acc'], last_full_acc=last['full_acc'],
                   stop_reason=r['stop_reason'], stop_epoch=r['stop_epoch'], status='done',
                   # the reported result is the best iterate
                   train_acc=b['acc'], spars=b['spars'], act=b['act'], mse=b['mse'],
                   full_acc=b['full_acc'], oos_acc=b['oos_acc'], best_epoch=b['epoch'],
                   best_cpu_seconds=b['cpu_seconds'])
    row['fit'] = int(row['train_acc'] == 1.0) if row['train_acc'] is not None else 0
    row['copied'] = int(bool(r.get('copied')))
    row['copied_from'] = r.get('copied_from', '')
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--datasets', nargs='+', default=None,
                    help='default: every file in classification/data/ plus moons, circles, blobs')
    ap.add_argument('--K', type=int, required=True, help='hidden neurons (paper: 5 and 10)')
    ap.add_argument('--ps', type=float, nargs='*', default=[1.0, 0.7, 0.4, 0.1],
                    help='gradient p values; give --ps with no values for none')
    ap.add_argument('--no_plain', action='store_true', help='do not run plain gradient')
    ap.add_argument('--no_milp', action='store_true', help='do not run any MIP formulation')
    ap.add_argument('--formulations', nargs='+', default=MIP_FORMULATIONS, choices=MIP_FORMULATIONS)
    ap.add_argument('--cpu_budget', type=float, default=900.0,
                    help='CPU seconds per run, every method (default 900)')
    ap.add_argument('--w_bound', type=float, default=10.0,
                    help='MIP: bound on each |v_k w_kj| in the first attempt (default 10)')
    ap.add_argument('--b_bound', type=float, default=100.0,
                    help='MIP: bound on each |v_k b_k| in the first attempt (default 100)')
    ap.add_argument('--retries', type=int, default=0,
                    help='MIP: if no solution is found, retry this many times with the bounds x10 '
                         '(default 0)')
    ap.add_argument('--tag', default='', help='label appended to every file name written')
    ap.add_argument('--jobs', type=int, default=12, help='runs in parallel (default 12)')
    ap.add_argument('--out_dir', required=True)
    args = ap.parse_args()

    datasets = args.datasets or (available_data_files() + list(SKLEARN_DATASETS))
    runs_dir = os.path.join(args.out_dir, 'runs')
    os.makedirs(runs_dir, exist_ok=True)
    sfx = f'_{args.tag}' if args.tag else ''

    skipped_ds, seeds_info = [], {}
    for ds in datasets:
        if dataset_size(ds) - N < MIN_HELDOUT:
            skipped_ds.append(ds)
        else:
            seeds_info[ds] = pick_seeds(ds)
    methods = ([] if args.no_milp else list(args.formulations)) + [f'p={p:g}' for p in args.ps] \
        + ([] if args.no_plain else ['plain'])
    jobs = [(ds, s, m) for m in methods for ds in datasets   # MIPs first: most variable run times
            for s in seeds_info.get(ds, ([], []))[0]]

    def base(ds, s, m):
        return os.path.join(runs_dir, f'{ds}_N{N}_s{s}_{m.replace("=", "")}{sfx}')

    with open(os.path.join(args.out_dir, f'seeds{sfx}.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'N', 'seeds_used', 'seeds_skipped'])
        for ds, (used, skipped) in seeds_info.items():
            w.writerow([ds, N, ' '.join(map(str, used)), ' '.join(map(str, skipped))])
        for ds in skipped_ds:
            w.writerow([ds, N, '', f'pair skipped: fewer than {MIN_HELDOUT} held-out rows'])

    done = {j for j in jobs if os.path.exists(base(*j) + '.json')}
    todo = [j for j in jobs if j not in done]
    log = open(os.path.join(args.out_dir, f'progress{sfx}.log'), 'a', encoding='utf-8')
    lock = threading.Lock()

    def emit(line):
        with lock:
            print(line, flush=True)
            log.write(line + '\n')
            log.flush()

    emit(f'started {datetime.datetime.now():%Y-%m-%d %H:%M:%S}: N={N} K={args.K} '
         f'methods: {", ".join(methods)}; {args.cpu_budget:g} s CPU per run; '
         f'{len(jobs)} runs, {len(done)} already done, {len(todo)} to run, {args.jobs} in parallel')
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futs = {}
        for j in todo:
            ds, s, m = j
            b = base(*j)
            common = ['--data', ds, '--N', str(N), '--K', str(args.K), '--seed', str(s),
                      '--threads', '1', '--out', b + '.json']
            if m in MIP_FORMULATIONS:
                cmd = [sys.executable, '-u', MILP, *common, '--formulation', m,
                       '--time_limit', str(args.cpu_budget), '--w_bound', str(args.w_bound),
                       '--b_bound', str(args.b_bound), '--retries', str(args.retries)]
            else:
                cmd = [sys.executable, '-u', TRAIN, *common, '--cpu_budget', str(args.cpu_budget),
                       *(['--plain'] if m == 'plain' else ['--p', m[2:]])]
            futs[pool.submit(run_one, cmd, b + '.log')] = j
        for i, fut in enumerate(as_completed(futs), 1):
            j = futs[fut]
            code, sec = fut.result()
            name = os.path.basename(base(*j))
            if code != 0 or not os.path.exists(base(*j) + '.json'):
                emit(f'[failed] {name}: exit {code}, see its .log')
                continue
            done.add(j)
            r = read_result(base(*j) + '.json', j[0], args.K, j[1], j[2], sec)
            stop = (r['status'] if j[2] in MIP_FORMULATIONS
                    else f'{r["stop_reason"]} at {r["stop_epoch"]} (best {r["best_epoch"]})')
            oos = f'{r["oos_acc"]:.3f}' if r['oos_acc'] is not None else '-'
            cpu = f'{r["cpu_seconds"]:.0f}' if r['cpu_seconds'] is not None else '?'
            emit(f'[{i}/{len(todo)}] {name}: fit={r["fit"]} spars={r["spars"]} oos acc={oos} | '
                 f'{stop}, CPU {cpu} s | elapsed {(time.time() - t0) / 60:.0f} min')

    with open(os.path.join(args.out_dir, f'runs{sfx}.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(read_result(base(*j) + '.json', j[0], args.K, j[1], j[2])
                    for j in jobs if j in done)
    emit(f'finished {datetime.datetime.now():%Y-%m-%d %H:%M:%S}: '
         f'{len(done)} of {len(jobs)} runs have results')
    log.close()


if __name__ == '__main__':
    main()
