"""
Find the sparsest single-hidden-layer ReLU network f(x) = sum_k v_k ReLU(w_k . x + b_k) with K
neurons that fits N sampled rows exactly, f(x_n) = y_n in {-1, +1}, with a mixed-integer
program (formulation.py, solved with Gurobi).

Same data as train_classification.py: N rows sampled with --seed, features min-max scaled to
[-1, 1], labels mapped to -1 / +1. The time limit is CPU time of this process, counted from
just after the data is loaded (model building counts). If no solution is found, the solve is
retried with every bound x10, up to --retries times, within the same time limit.

Example:
    python classification/milp_classification.py --data moons --N 10 --K 5 --seed 20 --formulation MILP6
"""
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')  # torch + gurobi OpenMP clash on Windows

import argparse
import json
import math
import time

import numpy as np
import gurobipy as gp

from train_classification import (SKLEARN_DATASETS, available_data_files, conflict_groups,
                                  load_sample, out_of_sample_mask)
import formulation
from formulation import FORMULATIONS, count_neurons, count_weights, decision


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True,
                    help=f"dataset: a file in classification/data/ ({', '.join(available_data_files())}) "
                         f"or one of {', '.join(SKLEARN_DATASETS)}, generated with scikit-learn")
    ap.add_argument('--N', type=int, required=True, help='number of training rows')
    ap.add_argument('--K', type=int, required=True, help='number of hidden neurons (at least 2)')
    ap.add_argument('--seed', type=int, required=True, help='seed for sampling')
    ap.add_argument('--formulation', required=True, choices=list(FORMULATIONS),
                    help='MINLP1 (paper: MINLP), MILP1 (MILP) or MILP6 (eMILP)')
    ap.add_argument('--w_bound', type=float, default=10.0, help='bound on |v_k w_kj| (default 10)')
    ap.add_argument('--b_bound', type=float, default=100.0, help='bound on |v_k b_k| (default 100)')
    ap.add_argument('--v_bound', type=float, default=1.0, help='bound on |v_k|, MINLP1 only (default 1)')
    ap.add_argument('--retries', type=int, default=0,
                    help='if no solution is found, retry this many times with all bounds x10 '
                         '(default 0)')
    ap.add_argument('--time_limit', type=float, default=900.0,
                    help='CPU seconds over all retries (default 900)')
    ap.add_argument('--threads', type=int, default=None, help='Gurobi threads (default: all)')
    ap.add_argument('--out', default=None, help='path to save the results as JSON')
    return ap.parse_args()


def main():
    args = parse_args()
    K, N = args.K, args.N
    if K < 2:
        raise SystemExit('K must be at least 2: f needs neurons of both signs to take both signs')
    gp.setParam('LogToConsole', 0)

    x_train, y_train, names, x_all, y_all, idx = load_sample(args.data, N, args.seed)
    X = x_train.numpy().astype(float)
    y = y_train.numpy().ravel().astype(float)
    X_all = x_all.numpy().astype(float)
    y_all = y_all.numpy().ravel().astype(float)
    oos = out_of_sample_mask(len(y_all), idx)
    D = X.shape[1]
    print(f'data={args.data}  N={N}  D={D}  K={K}  class balance (+1)={(y > 0).mean():.2f}')
    print(f'features: {", ".join(names[:-1])}  |  label: {names[-1]} (larger value -> +1)')
    print(f'MIP: {args.formulation}  exact: f(x_n) = y_n  time limit={args.time_limit:g} s CPU')

    result = {'formulation': args.formulation, 'args': vars(args), 'D': D,
              'features': names[:-1], 'label': names[-1], 'n_total': len(y_all),
              'n_oos': int(oos.sum()), 'train_idx': [int(i) for i in idx]}
    cpu0, wall0 = time.process_time(), time.time()   # budget starts after loading the data
    if conflict_groups(X, y):
        # identical inputs get identical outputs, so no network fits both labels
        print('status=Infeasible: the sample has identical features with opposite labels; '
              'not solving')
        result.update(status='Infeasible (conflicting points)')
    else:
        solve = FORMULATIONS[args.formulation]
        formulation.CPU_DEADLINE = cpu0 + args.time_limit
        attempts = []
        for attempt in range(args.retries + 1):
            scale = 10 ** attempt
            kw = dict(K=K, w_Bound=args.w_bound * scale, b_Bound=args.b_bound * scale,
                      threads=args.threads)
            if args.formulation == 'MINLP1':
                kw['v_Bound'] = args.v_bound * scale
            W, v, UB, status, nodes, runtime, LB = solve(X, y, **kw)
            objective = UB if math.isfinite(UB) else None
            attempts.append({'w_bound': kw['w_Bound'], 'b_bound': kw['b_Bound'],
                             'v_bound': kw.get('v_Bound', 1.0),
                             'status': status, 'UB': objective, 'LB': LB, 'nodes': nodes,
                             'runtime': runtime,
                             # one record per k' subproblem (MILP6 only)
                             'subproblems': [dict(s) for s in formulation.LAST_SUBPROBLEMS]
                             if args.formulation == 'MILP6' else None})
            print(f'attempt {attempt + 1}: bounds w={kw["w_Bound"]:g} b={kw["b_Bound"]:g}  '
                  f'status={status}  objective={UB:g}  LB={LB}  nodes={nodes}  {runtime:.1f} s')
            if W is not None or formulation._remaining() < 5:
                break
        result['attempts'] = attempts
        result.update(status=status, objective=objective, LB=LB,
                      nodes=sum(a['nodes'] for a in attempts),
                      runtime=sum(a['runtime'] for a in attempts),
                      cpu_seconds=time.process_time() - cpu0, wall_seconds=time.time() - wall0)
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
                  f'act={act}  gap={gap:.1f}%')
            print(f'whole-dataset acc={full_acc:.3f} ({len(y_all)} points)  '
                  f'out-of-sample acc={oos_acc if oos_acc is None else round(oos_acc, 3)} '
                  f'({int(oos.sum())} points)')
            # W: (D+1, K), rows 0..D-1 weights, row D bias: the path products v_k [w_k, b_k]
            result.update(full_acc=full_acc, oos_acc=oos_acc, mse=mse, acc=acc, spars=spars,
                          act=act, gap=gap, W=W[:-1].tolist(), b=W[-1].tolist(), v=v.tolist())

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w') as fh:
            json.dump(result, fh, indent=2)
        print(f'saved results to {args.out}')


if __name__ == '__main__':
    main()
