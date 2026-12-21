"""
Variant of train_classification.py that finds the network with a mixed-integer
program (formulation.py, solved with Gurobi) instead of gradient training.

Same data as train_classification.py: N rows sampled with --seed from a file in
classification/data/ (or generated with scikit-learn), features min-max scaled to [-1, 1],
labels mapped to -1 / +1. The MIP then finds the single-hidden-layer ReLU network
f(x) = sum_k v_k ReLU(w_k . x + b_k), with K neurons and v_k in {-1, +1}, that
has the fewest nonzero weights and biases among those classifying every training
point with a hard margin:  y_n f(x_n) >= margin  (or, with --exact, fitting the
labels exactly:  f(x_n) = y_n).

Examples:
    python classification/milp_classification.py --K 10 --N 10
    python classification/milp_classification.py --K 10 --N 10 --exact --refinedbounds
    python classification/milp_classification.py --K 5 --N 20 --data monks1 --time_limit 300
    python classification/milp_classification.py --K 4 --N 20 --data moons --noise 0.1 --formulation MILP2
"""
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')  # torch + gurobi OpenMP clash on Windows

import argparse
import json
import math
import time
from dataclasses import asdict
from decimal import Decimal

import numpy as np
import gurobipy as gp

from train_classification import (DEFAULT_DATA, SKLEARN_DATASETS, available_data_files,
                                  conflict_groups, load_sample, out_of_sample_mask)
import formulation
from bound_options import add_bound_options, bound_mode
from global_bounds import compute_global_bounds, compute_interpolation_bounds
from formulation import (MINLP1, MINLP2, MILP1, MILP2, MILP3, MILP4, MILP5a, MILP5b, MILP6,
                         count_neurons, count_weights, decision)

FORMULATIONS = {'MINLP1': MINLP1, 'MINLP2': MINLP2, 'MILP1': MILP1, 'MILP2': MILP2,
                'MILP3': MILP3, 'MILP4': MILP4, 'MILP5a': MILP5a, 'MILP5b': MILP5b,
                'MILP6': MILP6}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--K', type=int, required=True, help='number of hidden neurons (at least 2)')
    ap.add_argument('--N', type=int, required=True,
                    help='number of training samples (drawn from a file, or generated)')
    ap.add_argument('--data', default=DEFAULT_DATA,
                    help=f"dataset (default {DEFAULT_DATA}): a file in classification/data/ "
                         f"({', '.join(available_data_files())}), a path to a comma-separated "
                         "file with the class label in the last column, or one of "
                         f"{', '.join(SKLEARN_DATASETS)} to generate with scikit-learn")
    gen = ap.add_argument_group('scikit-learn generated datasets')
    gen.add_argument('--noise', type=float, default=0.0,
                     help='std of Gaussian noise for moons/circles (default 0)')
    gen.add_argument('--factor', type=float, default=0.5,
                     help='inner/outer radius ratio for circles (default 0.5)')
    gen.add_argument('--n_features', type=int, default=2,
                     help='input dimension for blobs (default 2)')
    gen.add_argument('--cluster_std', type=float, default=1.0,
                     help='cluster std for blobs (default 1.0)')
    gen.add_argument('--n_total', type=int, default=1000,
                     help='points generated; N of them are sampled for training and all are '
                          'used for the whole-dataset accuracy (default 1000)')
    ap.add_argument('--seed', type=int, default=20, help='seed for sampling')
    ap.add_argument('--no_scale', action='store_true',
                    help='do not min-max scale features to [-1, 1]')
    ap.add_argument('--check_conflicts', action='store_true',
                    help='print the identical-feature / opposite-label report of '
                         'train_classification.py before solving')
    mip = ap.add_argument_group('MIP')
    mip.add_argument('--formulation', default='MILP3', choices=list(FORMULATIONS),
                     help='formulation from formulation.py (default MILP3)')
    mip.add_argument('--margin', type=float, default=1.0,
                     help='hard margin: y_n f(x_n) >= margin (default 1; ignored with --exact)')
    mip.add_argument('--exact', action='store_true',
                     help='fit the labels exactly, f(x_n) = y_n in {-1, +1}, instead of the hard '
                          'margin (the target that train_classification.py fits by MSE)')
    add_bound_options(mip)
    mip.add_argument('--w_bound', type=float, default=1.0,
                     help='bound on |v_k w_kj| (default 1)')
    mip.add_argument('--b_bound', type=float, default=1.0,
                     help='bound on |v_k b_k| (default 1)')
    mip.add_argument('--v_bound', type=float, default=1.0,
                     help='bound on |v_k|, MINLP1 only (default 1)')
    mip.add_argument('--retries', type=int, default=3,
                     help='if no solution is found, retry this many times with all bounds '
                          'x10 (default 3)')
    mip.add_argument('--time_limit', type=float, default=600.0,
                     help='total solver time limit in seconds, over all retries (default 600); '
                          'CPU time of this process with --cpu_time, wall time otherwise')
    mip.add_argument('--cpu_time', action='store_true',
                     help='measure --time_limit in CPU time of this process, from just after the '
                          'data is loaded (model building counts); stops Gurobi with a callback')
    mip.add_argument('--wall_limit', type=float, default=None,
                     help='with --cpu_time: optional wall-time cap (default: none, so every run '
                          'gets its full CPU budget; a cap can cut runs short when the machine '
                          'sleeps, as it did for 21 runs of experiment 10)')
    mip.add_argument('--threads', type=int, default=None, help='Gurobi threads (default: all)')
    mip.add_argument('--verbose', action='store_true', help='show the Gurobi log on screen')
    mip.add_argument('--gurobi_log', default=None,
                     help='write the Gurobi log to this file (MILP2/MILP3 add _k<k\'> per subproblem)')
    ap.add_argument('--out', default=None, help='optional path to save the results as JSON')
    return ap.parse_args()


def solver_bound(value):
    """Round up for Gurobi. Variable bounds >= 1e20 are treated as infinite."""
    if value >= 10**20:
        return gp.GRB.INFINITY
    b = float(value)
    if b < value:
        b = math.nextafter(b, math.inf)
    return b if b < 1e20 else gp.GRB.INFINITY


def main():
    args = parse_args()
    K, N = args.K, args.N
    if K < 2:
        raise SystemExit('K must be at least 2: f needs neurons of both signs to take both signs')
    gp.setParam('LogToConsole', 1 if args.verbose else 0)

    x_train, y_train, names, _, x_all, y_all, idx = load_sample(args.data, N, args.seed,
                                                                scale=not args.no_scale, args=args)
    X = x_train.numpy().astype(float)
    y = y_train.numpy().ravel().astype(float)
    X_all = x_all.numpy().astype(float)
    y_all = y_all.numpy().ravel().astype(float)
    oos = out_of_sample_mask(len(y_all), idx)
    D = X.shape[1]
    print(f'data={os.path.basename(args.data)}  N={N}  D={D}  K={K}  '
          f'class balance (+1)={(y > 0).mean():.2f}')
    print(f'features: {", ".join(names[:-1])}  |  label: {names[-1]} (larger value -> +1)')
    constraint = 'exact: f(x_n) = y_n' if args.exact else f'hard margin: y_n f(x_n) >= {args.margin:g}'
    print(f'MIP: {args.formulation}  {constraint}  time limit={args.time_limit:g} s '
          f'{"CPU" if args.cpu_time else "wall"}')

    result = {'formulation': args.formulation, 'args': vars(args), 'D': D, 'features': names[:-1], 'label': names[-1],
              'n_total': len(y_all), 'n_oos': int(oos.sum()), 'train_idx': [int(i) for i in idx]}
    cpu0, wall0 = time.process_time(), time.time()   # budget starts after loading the data
    if conflict_groups(X, y):
        # identical inputs get identical outputs, so no network meets the margin on both
        print('status=Infeasible: the sample has identical features with opposite labels '
              '(run with --check_conflicts for details); not solving')
        result.update(status='Infeasible (conflicting points)')
    else:
        solve = FORMULATIONS[args.formulation]
        w_bound, b_bound, v_bound, retries = args.w_bound, args.b_bound, args.v_bound, args.retries
        options = {}
        mode = bound_mode(args)
        if mode:
            margin = None if args.exact else args.margin
            if args.refinedbounds:
                bounds = compute_interpolation_bounds(X, y, K, different_targets=True,
                                                      margin=margin, allow_narrow=True)
            else:
                bounds = compute_global_bounds(X, y, K, margin=margin)
            w_bound = solver_bound(bounds.w_bound)
            b_bound = solver_bound(bounds.b_bound)
            v_bound, retries = 1.0, 0
            options = dict(indicators=True, objective_bound=bounds.objective_bound)
            # Preserve huge integers even in readers limited to double precision.
            result[f'{mode}_bounds'] = {k: str(Decimal(v)) if v is not None and v >= 10**308 else v
                                        for k, v in asdict(bounds).items()}
            if args.refinedbounds:
                result['refined_bounds']['heuristic'] = bounds.heuristic
                print('Refined bounds can exclude the sparsest network. Optimality applies '
                      'within the model bounds.')
                if bounds.heuristic:
                    print(f'WARNING: K={K} is below the number of distinct training inputs. '
                          'Refined bounds are heuristic here and may exclude all fits.')
            paths = 'no path-count cap' if bounds.heuristic else f'paths <= {bounds.objective_bound}'
            print(f'{mode} bounds: w={Decimal(bounds.w_bound):.5g} '
                  f'b={Decimal(bounds.b_bound):.5g}  {paths}  '
                  'using indicator constraints, no retries')
            if max(w_bound, b_bound) >= gp.GRB.INFINITY:
                print('Gurobi treats bounds >= 1e20 as infinite. Those variable domains '
                      'are left unrestricted (null in attempts).')
        if args.cpu_time:
            # the CPU-time callback alone stops the solve, unless a wall cap is asked for
            formulation.CPU_DEADLINE = cpu0 + args.time_limit
            deadline = wall0 + args.wall_limit if args.wall_limit is not None else None
        else:
            deadline = wall0 + args.time_limit
        attempts = []
        for attempt in range(retries + 1):
            scale = 10 ** attempt
            timeout = gp.GRB.INFINITY if deadline is None else max(deadline - time.time(), 1.0)
            kw = dict(K=K, w_Bound=w_bound * scale, b_Bound=b_bound * scale,
                      timeout_seconds=timeout, deadline=deadline,
                      log_file=args.gurobi_log, threads=args.threads,
                      # regression mode with targets y in {-1, +1} = exact interpolation
                      classification=not args.exact, margin=args.margin, **options)
            if args.formulation == 'MINLP1':
                kw['v_Bound'] = v_bound * scale
            W, v, UB, status, nodes, runtime, LB = solve(X, y, **kw)
            # A failed solve returns +inf. Use JSON null as for the subproblems.
            objective = UB if math.isfinite(UB) else None
            w, b = kw['w_Bound'], kw['b_Bound']
            attempts.append({'w_bound': w if w < gp.GRB.INFINITY else None,
                             'b_bound': b if b < gp.GRB.INFINITY else None,
                             'v_bound': kw.get('v_Bound', 1.0), **options,
                             'status': status, 'UB': objective, 'LB': LB, 'nodes': nodes,
                             'runtime': runtime,
                             # one record per k' subproblem (k'-loop formulations only)
                             'subproblems': [dict(s) for s in formulation.LAST_SUBPROBLEMS]
                             if args.formulation in ('MILP2', 'MILP3', 'MILP4', 'MILP5a',
                                                     'MILP5b', 'MILP6') else None})
            print(f'attempt {attempt + 1}: bounds w={w if w < gp.GRB.INFINITY else math.inf:g} '
                  f'b={b if b < gp.GRB.INFINITY else math.inf:g}  '
                  f'status={status}  objective={UB:g}  LB={LB}  nodes={nodes}  {runtime:.1f} s')
            if W is not None or formulation._remaining(deadline) < 5:
                break
        result['attempts'] = attempts
        result.update(status=status, objective=objective, LB=LB,
                      nodes=sum(a['nodes'] for a in attempts),
                      runtime=sum(a['runtime'] for a in attempts),
                      cpu_seconds=time.process_time() - cpu0, wall_seconds=time.time() - wall0,
                      wall_limit=args.wall_limit if args.cpu_time else None,
                      wall_capped=bool(args.cpu_time and deadline is not None
                                       and time.time() >= deadline - 1))
        print(f'CPU {result["cpu_seconds"]:.1f} s, wall {result["wall_seconds"]:.1f} s')

        if W is None:
            print(f'no solution found (status={status})')
        else:
            f = decision(W, v, X)
            acc = float(np.mean(np.sign(f) == y))
            mse = float(np.mean((f - y) ** 2))
            spars, act = count_weights(W), count_neurons(W)
            gap = (UB - LB) / UB * 100 if LB is not None and UB > 0 else float('nan')
            # sign(0) = 0 counts as an error, as in train_classification.py
            correct = np.sign(decision(W, v, X_all)) == y_all
            full_acc = float(np.mean(correct))
            oos_acc = float(np.mean(correct[oos])) if oos.any() else None
            print(f'status={status}  MSE={mse:.2e}  train acc={acc:.3f}  spars={spars}  '
                  f'act={act}  min margin={float(np.min(y * f)):.3f}  gap={gap:.1f}%')
            print(f'whole-dataset acc={full_acc:.3f} ({len(y_all)} points)  '
                  f'out-of-sample acc={oos_acc if oos_acc is None else round(oos_acc, 3)} '
                  f'({int(oos.sum())} points)')
            result.update(full_acc=full_acc, oos_acc=oos_acc)
            # W: (D+1, K), rows 0..D-1 weights, row D bias; already the path products
            # v_k [w_k, b_k] since v_k in {-1, +1}
            result.update(mse=mse, acc=acc, spars=spars, act=act,
                          min_margin=float(np.min(y * f)), gap=gap,
                          W=W[:-1].tolist(), b=W[-1].tolist(), v=v.tolist())

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w') as fh:
            json.dump(result, fh, indent=2)
        print(f'saved results to {args.out}')


if __name__ == '__main__':
    main()
