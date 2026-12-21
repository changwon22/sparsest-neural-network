"""
Train a single-hidden-layer ReLU network with the reweighted l1 (lp path-norm)
update from high_d.ipynb, on a random sample of a classification dataset.

Examples:
    python classification/train_classification.py --p 0.7 --K 100 --N 50
    python classification/train_classification.py --p 0.7 --K 100 --N 50 --data credit-approval
    python classification/train_classification.py --p 0.7 --K 100 --N 50 --data moons --noise 0.2
    python classification/train_classification.py --p 0.7 --K 100 --N 50 --data blobs --n_features 10
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, 'data')
DEFAULT_DATA = 'banknote-authentication'
SKLEARN_DATASETS = ('moons', 'circles', 'blobs')


def available_data_files():
    """Dataset names in classification/data/ (file names without '.txt')."""
    if not os.path.isdir(DATA_DIR):
        return []
    return sorted(f[:-4] for f in os.listdir(DATA_DIR) if f.endswith('.txt'))


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--p', type=float, default=None,
                    help='exponent p of the lp path norm (required unless --plain)')
    ap.add_argument('--K', type=int, required=True, help='number of hidden neurons')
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
    ap.add_argument('--seed', type=int, default=20, help='seed for sampling and initialization')
    ap.add_argument('--epochs', type=int, default=100000)
    ap.add_argument('--lr', type=float, default=0.01, help='learning rate gamma')
    ap.add_argument('--lambda_reg', type=float, default=0.005, help='regularization weight')
    ap.add_argument('--eps', type=float, default=1e-6, help='threshold for counting nonzeros')
    snap = ap.add_mutually_exclusive_group()
    snap.add_argument('--snapshot_fix', dest='snapshot_fix', action='store_true', default=True,
                      help='(default) compute the reweighting from copies of the weights taken '
                           'before the Adam step: old v x old w')
    snap.add_argument('--no_snapshot_fix', dest='snapshot_fix', action='store_false',
                      help='original notebook behaviour: the snapshot of v is a view, so the '
                           'reweighting uses new v x old w (new v x new w with --no_bias_sparsity)')
    ap.add_argument('--no_bias_sparsity', action='store_true',
                    help='do not include/penalize hidden biases in the sparsity measure')
    ap.add_argument('--no_scale', action='store_true',
                    help='do not min-max scale features to [-1, 1]')
    ap.add_argument('--check_conflicts', action='store_true',
                    help='before training, report training points (and, for files, rows of the '
                         'whole dataset) with identical features but opposite labels, and the '
                         'lowest MSE any model can reach on the sample')
    ap.add_argument('--plain', action='store_true',
                    help='plain gradient descent: Adam on the MSE only, no reweighted l1 step '
                         '(lambda = 0; --p and --lambda_reg are ignored)')
    ap.add_argument('--threads', type=int, default=None, help='PyTorch threads (default: all)')
    stop = ap.add_argument_group('best iterate, CPU budget and early stopping')
    stop.add_argument('--eval_every', type=int, default=0,
                      help='every this many epochs, check the training fit and nonzeros and keep '
                           'the best iterate: the first that fits the sample (all signs correct), '
                           'then any that fits with strictly fewer nonzeros; before any fit, '
                           'higher training accuracy, then fewer nonzeros. 0 (default): off, the result is the '
                           'last iterate only')
    stop.add_argument('--cpu_budget', type=float, default=None,
                      help='stop after this many seconds of CPU time of this process, counted from '
                           'just after the data is loaded (checked every --eval_every epochs)')
    stop.add_argument('--stop_mult', type=float, default=None,
                      help='stop at the first check with epoch >= stop_mult x e_best and epoch >= '
                           'e_best + stop_patience, e_best = epoch of the best iterate')
    stop.add_argument('--stop_patience', type=int, default=0,
                      help='see --stop_mult (default 0)')
    ap.add_argument('--log_every', type=int, default=5000,
                    help='print and save to the history every this many epochs (default 5000)')
    ap.add_argument('--out', default=None, help='optional path to save metrics as JSON')
    args = ap.parse_args()
    if args.p is None and not args.plain:
        ap.error('--p is required unless --plain')
    if args.plain:
        args.p, args.lambda_reg = 1.0, 0.0   # only used for the lp path norm printed in the log
    if (args.cpu_budget is not None or args.stop_mult is not None) and args.eval_every <= 0:
        ap.error('--cpu_budget and --stop_mult need --eval_every > 0')
    return args


def resolve_data_file(data):
    """Accept a path, or the name of a file in classification/data/ with or without '.txt'."""
    for cand in (data, os.path.join(DATA_DIR, data), os.path.join(DATA_DIR, data + '.txt')):
        if os.path.isfile(cand):
            return cand
    raise FileNotFoundError(f"no dataset '{data}'. Use a file path, one of {available_data_files()}, "
                            f"or a generated dataset: {list(SKLEARN_DATASETS)}")


def generate_sklearn(name, N, seed, args):
    from sklearn import datasets  # only needed for generated data

    if name == 'moons':
        X, labels = datasets.make_moons(n_samples=N, noise=args.noise, random_state=seed)
    elif name == 'circles':
        X, labels = datasets.make_circles(n_samples=N, noise=args.noise, factor=args.factor,
                                          random_state=seed)
    elif name == 'blobs':
        X, labels = datasets.make_blobs(n_samples=N, centers=2, n_features=args.n_features,
                                        cluster_std=args.cluster_std, random_state=seed)
    return X, labels


def read_header(path):
    """Column names from the first line, or None if the first line is numeric data."""
    with open(path) as f:
        first = f.readline().strip().split(',')
    try:
        [float(v) for v in first]
        return None
    except ValueError:
        return [v.strip() for v in first]


def conflict_groups(X, y):
    """Groups of rows with identical features but both labels: list of row-index arrays."""
    _, inv = np.unique(X, axis=0, return_inverse=True)
    inv = inv.ravel()
    groups = []
    for g in np.unique(inv):
        rows = np.flatnonzero(inv == g)
        if len(np.unique(y[rows])) > 1:
            groups.append(rows)
    return groups


def report_conflicts(X, y, idx, whole_dataset):
    """Print identical-feature / opposite-label points in the sample (idx) and, for a
    file, in the whole dataset. Also print the lowest MSE any model can reach on the
    sample: each group of identical inputs is best fit by the mean of its targets."""
    Xs, ys = X[idx], y[idx]
    groups = conflict_groups(Xs, ys)
    _, inv = np.unique(Xs, axis=0, return_inverse=True)
    inv = inv.ravel()
    means = np.bincount(inv, weights=ys) / np.bincount(inv)
    floor = float(np.mean((ys - means[inv]) ** 2))
    print(f'conflicts in training sample: {len(groups)} group(s) of identical features with '
          f'opposite labels ({sum(len(g) for g in groups)} of {len(ys)} points); '
          f'lowest reachable MSE = {floor:.4g}')
    for g in groups:
        rows = ', '.join(f'row {idx[i] + 1} (label {ys[i]:+.0f})' for i in g)
        print(f'  features [{", ".join(f"{v:g}" for v in Xs[g[0]])}]: {rows}')
    if whole_dataset:
        full = conflict_groups(X, y)
        n_distinct = len(np.unique(X, axis=0))
        print(f'conflicts in whole dataset: {len(full)} of {n_distinct} distinct feature vectors '
              f'occur with both labels ({sum(len(g) for g in full)} of {len(y)} rows)')
    return floor


def load_sample(data, N, seed, scale, args):
    """Return N training points drawn without replacement from the whole dataset: the
    rows of a data file, or n_total points generated with scikit-learn. Also returns
    the whole dataset (scaled the same way) for evaluating the trained model on it, and
    the indices of the training rows in it (the other rows are the out-of-sample rows)."""
    if data in SKLEARN_DATASETS:
        if N > args.n_total:
            raise ValueError(f'N={N} exceeds --n_total={args.n_total}')
        X, labels = generate_sklearn(data, args.n_total, seed, args)
        names = [f'x{j + 1}' for j in range(X.shape[1])] + ['class']
        idx = np.random.default_rng(seed).choice(len(X), size=N, replace=False)
    else:
        path = resolve_data_file(data)
        names = read_header(path)
        arr = np.loadtxt(path, delimiter=',', skiprows=1 if names else 0, ndmin=2)
        if names is None:
            names = [f'x{j + 1}' for j in range(arr.shape[1] - 1)] + ['class']
        X, labels = arr[:, :-1], arr[:, -1]
        if N > len(X):
            raise ValueError(f'N={N} exceeds dataset size {len(X)}')
        idx = np.random.default_rng(seed).choice(len(X), size=N, replace=False)

    classes = np.unique(labels)
    if len(classes) != 2:
        raise ValueError(f'expected 2 classes, found {len(classes)}: {classes}')

    # binary labels -> {-1, +1} targets for the MSE loss
    y = np.where(labels == classes[1], 1.0, -1.0)

    mse_floor = None
    if args.check_conflicts:  # on the unscaled features
        mse_floor = report_conflicts(X, y, idx, whole_dataset=True)

    if scale:  # match the notebook's Unif[-1,1] input range (scaled over the whole dataset)
        lo, hi = X.min(axis=0), X.max(axis=0)
        X = 2 * (X - lo) / np.where(hi > lo, hi - lo, 1.0) - 1

    x_train = torch.tensor(X[idx], dtype=torch.float32)
    y_train = torch.tensor(y[idx], dtype=torch.float32).view(-1, 1)
    x_all = torch.tensor(X, dtype=torch.float32)
    y_all = torch.tensor(y, dtype=torch.float32).view(-1, 1)
    return x_train, y_train, names, mse_floor, x_all, y_all, idx


def out_of_sample_mask(n_total, idx):
    """Boolean mask of the rows not used for training."""
    mask = np.ones(n_total, dtype=bool)
    mask[idx] = False
    return mask


# Single-hidden-layer ReLU network (same as the notebook)
class ReLURegNet(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.hidden = nn.Linear(input_dim, hidden_dim, bias=True)   # w_k, b_k
        self.output = nn.Linear(hidden_dim, 1, bias=False)          # v_k
        self.relu = nn.ReLU()

    def forward(self, x):
        z = self.hidden(x)
        return self.output(self.relu(z)), z


def path_products(model, incl_bias):
    if incl_bias:
        W = torch.cat((model.hidden.weight, model.hidden.bias[:, None]), dim=1)
    else:
        W = model.hidden.weight
    V = model.output.weight.view(-1, 1)
    return W * V


def lp_path_norm(model, p, incl_bias):
    return path_products(model, incl_bias).abs().pow(p).sum().item()


def count_nonzero(model, eps, incl_bias):
    return int(path_products(model, incl_bias).abs().gt(eps).sum().item())


def count_active_neurons(model, eps, incl_bias):
    return int(path_products(model, incl_bias).abs().ge(eps).any(dim=1).sum().item())


def zero_small_paths(model, eps, incl_bias):
    """Set to exactly 0 the hidden weights (and biases) whose path weight |v_k w_kj| is at
    most eps, i.e. those not counted as nonzero."""
    with torch.no_grad():
        small = path_products(model, incl_bias).abs().le(eps)
        if incl_bias:
            model.hidden.weight[small[:, :-1]] = 0.0
            model.hidden.bias[small[:, -1]] = 0.0
        else:
            model.hidden.weight[small] = 0.0


def main():
    args = parse_args()
    p, K, N = args.p, args.K, args.N
    gamma, lambda_reg, eps = args.lr, args.lambda_reg, args.eps
    incl_bias = not args.no_bias_sparsity
    if args.threads is not None:
        torch.set_num_threads(args.threads)

    torch.manual_seed(args.seed)
    x_train, y_train, names, mse_floor, x_all, y_all, idx = load_sample(
        args.data, N, args.seed, scale=not args.no_scale, args=args)
    oos = torch.tensor(out_of_sample_mask(len(y_all), idx))
    D = x_train.shape[1]
    print(f'data={os.path.basename(args.data)}  N={N}  D={D}  K={K}  '
          f'{"plain (no sparsity step)" if args.plain else f"p={p}"}  '
          f'class balance (+1)={(y_train > 0).float().mean().item():.2f}')
    print(f'features: {", ".join(names[:-1])}  |  label: {names[-1]} (larger value -> +1)')
    print(f'snapshot: {"fixed (old v x old w)" if args.snapshot_fix else "original notebook (--no_snapshot_fix)"}')
    if args.eval_every:
        print(f'best iterate checked every {args.eval_every} epochs; stop: '
              + (f'epoch >= max({args.stop_mult:g} x e_best, e_best + {args.stop_patience})'
                 if args.stop_mult is not None else 'none')
              + (f', CPU budget {args.cpu_budget:g} s' if args.cpu_budget is not None else '')
              + f', at most {args.epochs} epochs')

    model = ReLURegNet(D, K)
    opt = optim.Adam(model.parameters(), lr=gamma)
    criterion = nn.MSELoss()

    def train_metrics(m):
        with torch.no_grad():
            pred, _ = m(x_train)
            mse = criterion(pred, y_train).item()
            acc = (torch.sign(pred) == y_train).float().mean().item()
        return mse, acc, count_nonzero(m, eps, incl_bias), count_active_neurons(m, eps, incl_bias)

    def data_accs(m):
        """Accuracy on the whole dataset and on the out-of-sample rows (None if there are none)."""
        with torch.no_grad():
            correct = (torch.sign(m(x_all)[0]) == y_all).view(-1)
        oos_acc = correct[oos].float().mean().item() if oos.any() else None
        return correct.float().mean().item(), oos_acc

    history = {'epoch': [], 'mse': [], 'acc': [], 'spars': [], 'act': [], 'lp': []}
    best = None          # best iterate: key, epoch, CPU time, weights
    improvements = []    # [epoch, cpu s, train acc, spars, act, mse] at each new best
    stop_reason = 'epochs'
    cpu0, wall0 = time.process_time(), time.time()   # budget starts after loading the data

    for epoch in range(1, args.epochs + 1):
        # Weights before the Adam step, used for the reweighting below.
        # --no_snapshot_fix reproduces the notebook: prev_V is a view of the output
        # weights, so the in-place Adam step also changes it (prev_W is a copy when
        # biases are included, because torch.cat allocates a new tensor, and a view
        # otherwise). --snapshot_fix (default) takes real copies of both.
        prev_V = model.output.weight.view(-1, 1)
        if incl_bias:
            prev_W = torch.cat((model.hidden.weight, model.hidden.bias[:, None]), dim=1)
        else:
            prev_W = model.hidden.weight
        if args.snapshot_fix:
            prev_V, prev_W = prev_V.detach().clone(), prev_W.detach().clone()

        opt.zero_grad()
        y_pred, _ = model(x_train)
        loss = criterion(y_pred, y_train)
        loss.backward()
        opt.step()

        if epoch > 5 and not args.plain:  # reweighted l1 update
            with torch.no_grad():
                prev_prod = prev_V * prev_W
                C = lambda_reg * gamma * p * prev_prod.abs().pow(p - 1)
                new_prod = path_products(model, incl_bias)
                u = torch.where(new_prod.abs() <= C, torch.zeros_like(new_prod),
                                new_prod - C * new_prod.sign())
                u_norms = torch.linalg.vector_norm(u, dim=1, ord=2)
                mask = u_norms >= eps
                den = torch.sqrt(u_norms).masked_fill(~mask, 1.0)
                u_div = (u.abs() / den[:, None]).masked_fill(~mask[:, None], 0.0)

                model.output.weight.data = (torch.sqrt(u_norms).reshape(model.output.weight.shape)
                                            * torch.sign(model.output.weight.data))
                if incl_bias:
                    model.hidden.weight.data = (u_div[:, :-1].reshape(model.hidden.weight.shape)
                                                * torch.sign(model.hidden.weight.data))
                    model.hidden.bias.data = (u_div[:, -1].reshape(model.hidden.bias.shape)
                                              * torch.sign(model.hidden.bias.data))
                else:
                    model.hidden.weight.data = (u_div.reshape(model.hidden.weight.shape)
                                                * torch.sign(model.hidden.weight.data))

        stop = False
        if args.eval_every and epoch % args.eval_every == 0:
            mse, acc, spars, act = train_metrics(model)
            # fitted (all signs correct) beats unfitted; then fewer nonzeros, or before
            # any fit, higher training accuracy and then fewer nonzeros; ties keep the
            # earlier iterate
            key = (0, spars) if acc == 1.0 else (1, -acc, spars)
            if best is None or key < best['key']:
                cpu = time.process_time() - cpu0
                best = dict(key=key, epoch=epoch, cpu=cpu, state=copy.deepcopy(model.state_dict()))
                improvements.append([epoch, round(cpu, 3), acc, spars, act, mse])
            if (args.stop_mult is not None and epoch >= args.stop_mult * best['epoch']
                    and epoch >= best['epoch'] + args.stop_patience):
                stop, stop_reason = True, 'rule'
            elif args.cpu_budget is not None and time.process_time() - cpu0 >= args.cpu_budget:
                stop, stop_reason = True, 'budget'

        if epoch % args.log_every == 0 or epoch == 1 or epoch == args.epochs or stop:
            mse, acc, spars, act = train_metrics(model)
            lp = lp_path_norm(model, p, incl_bias)
            for key, val in zip(history, (epoch, mse, acc, spars, act, lp)):
                history[key].append(val)
            print(f'Epoch {epoch}:  MSE={mse:.2e}  train acc={acc:.3f}  '
                  f'spars={spars}  act={act}  lp={lp:.4f}')
        if stop:
            break

    cpu_seconds, wall_seconds = time.process_time() - cpu0, time.time() - wall0
    print(f'stopped at epoch {epoch} ({stop_reason}); CPU {cpu_seconds:.1f} s, wall {wall_seconds:.1f} s')

    # last iterate: accuracy on the whole dataset (all rows of the file, or all generated
    # points, training rows included) and on the rows outside the training sample
    mse, acc, spars, act = train_metrics(model)
    full_acc, oos_acc = data_accs(model)
    last = dict(epoch=epoch, mse=mse, acc=acc, spars=spars, act=act, full_acc=full_acc,
                oos_acc=oos_acc)
    print(f'last iterate: train acc={acc:.3f} spars={spars} whole-dataset acc={full_acc:.3f} '
          f'({len(y_all)} points)  out-of-sample acc='
          f'{oos_acc if oos_acc is None else round(oos_acc, 3)} ({int(oos.sum())} points)')

    best_out = None
    if best is not None:
        bm = ReLURegNet(D, K)
        bm.load_state_dict(best['state'])
        b_mse, b_acc, b_spars, b_act = train_metrics(bm)
        zeroed = copy.deepcopy(bm)
        zero_small_paths(zeroed, eps, incl_bias)
        z_mse, z_acc, z_spars, z_act = train_metrics(zeroed)
        reverted = z_acc < b_acc     # zeroing tiny weights must not change the fit
        if not reverted:
            bm, (b_mse, b_acc, b_spars, b_act) = zeroed, (z_mse, z_acc, z_spars, z_act)
        b_full, b_oos = data_accs(bm)
        best_out = dict(epoch=best['epoch'], cpu_seconds=best['cpu'], mse=b_mse, acc=b_acc,
                        spars=b_spars, act=b_act, full_acc=b_full, oos_acc=b_oos,
                        zeroing_reverted=reverted,
                        W=bm.hidden.weight.detach().T.tolist(),
                        b=bm.hidden.bias.detach().tolist(),
                        v=bm.output.weight.detach().view(-1).tolist())
        print(f'best iterate (epoch {best["epoch"]}): train acc={b_acc:.3f} spars={b_spars} '
              f'act={b_act} whole-dataset acc={b_full:.3f}  out-of-sample acc='
              f'{b_oos if b_oos is None else round(b_oos, 3)}'
              f'{"  (zeroing tiny weights reverted)" if reverted else ""}')

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        # last weights in the MILP layout: W (D x K), b (K), v (K)
        weights = {'W': model.hidden.weight.detach().T.tolist(),
                   'b': model.hidden.bias.detach().tolist(),
                   'v': model.output.weight.detach().view(-1).tolist()}
        with open(args.out, 'w') as f:
            json.dump({'args': vars(args), 'D': D, 'features': names[:-1], 'label': names[-1],
                       'mse_floor': mse_floor, 'full_acc': full_acc, 'oos_acc': oos_acc,
                       'n_total': len(y_all), 'n_oos': int(oos.sum()),
                       'train_idx': [int(i) for i in idx],
                       'stop_reason': stop_reason, 'stop_epoch': epoch,
                       'cpu_seconds': cpu_seconds, 'wall_seconds': wall_seconds,
                       'last': last, 'best': best_out, 'improvements': improvements,
                       'history': history, **weights}, f, indent=1)
        print(f'saved metrics to {args.out}')


if __name__ == '__main__':
    main()
