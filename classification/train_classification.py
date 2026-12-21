"""
Gradient-descent baseline: train a single-hidden-layer ReLU network
f(x) = sum_k v_k ReLU(w_k . x + b_k) on N rows of a classification dataset, with Adam on the
MSE and, unless --plain, the reweighted l1 / lp proximal step on the path weights v_k w_kj
(and path biases v_k b_k) of Nakhleh and Nowak (see ALGORITHM.md).

The best iterate is checked every EVAL_EVERY epochs: the first that fits the sample (every
training sign correct), then any fit with strictly fewer nonzero paths; before any fit, higher
training accuracy, then fewer nonzeros. The run stops at the first check with
epoch >= max(STOP_MULT x e_best, e_best + STOP_PATIENCE), when the CPU budget is used up, or
after --epochs epochs.

Example:
    python classification/train_classification.py --data moons --N 10 --K 5 --seed 20 --p 0.7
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
SKLEARN_DATASETS = ('moons', 'circles', 'blobs')
N_GENERATED = 1000          # points generated for a scikit-learn dataset (N of them for training)

LR = 0.01                   # Adam learning rate gamma
LAMBDA = 0.005              # regularization weight lambda (0 for plain GD)
EPS = 1e-6                  # a path counts as nonzero if |v_k w_kj| > EPS
EVAL_EVERY = 100            # epochs between checks of the best iterate and the stopping rule
STOP_MULT, STOP_PATIENCE = 3.0, 30000
LOG_EVERY = 1000            # epochs between history entries


def available_data_files():
    """Dataset names in classification/data/ (file names without '.txt')."""
    return sorted(f[:-4] for f in os.listdir(DATA_DIR) if f.endswith('.txt'))


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True,
                    help=f"dataset: a file in classification/data/ ({', '.join(available_data_files())}) "
                         f"or one of {', '.join(SKLEARN_DATASETS)}, generated with scikit-learn")
    ap.add_argument('--N', type=int, required=True, help='number of training rows')
    ap.add_argument('--K', type=int, required=True, help='number of hidden neurons')
    ap.add_argument('--seed', type=int, required=True, help='seed for sampling and initialization')
    method = ap.add_mutually_exclusive_group(required=True)
    method.add_argument('--p', type=float, help='exponent p of the reweighted lp step')
    method.add_argument('--plain', action='store_true',
                        help='plain GD: Adam on the MSE only, no sparsity step (lambda = 0)')
    ap.add_argument('--cpu_budget', type=float, default=900.0,
                    help='CPU seconds of this process, counted after loading the data (default 900)')
    ap.add_argument('--epochs', type=int, default=10_000_000, help='epoch cap (default 10^7)')
    ap.add_argument('--threads', type=int, default=None, help='PyTorch threads (default: all)')
    ap.add_argument('--out', default=None, help='path to save the results as JSON')
    args = ap.parse_args()
    if args.plain:
        args.p = 1.0            # only used for the lp path norm printed in the log
    return args


def generate_sklearn(name, n, seed):
    from sklearn import datasets  # only needed for generated data

    if name == 'moons':
        return datasets.make_moons(n_samples=n, noise=0.0, random_state=seed)
    if name == 'circles':
        return datasets.make_circles(n_samples=n, noise=0.0, factor=0.5, random_state=seed)
    return datasets.make_blobs(n_samples=n, centers=2, n_features=2, cluster_std=1.0,
                               random_state=seed)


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


def load_sample(data, N, seed, scale=True):
    """N training rows drawn without replacement from the whole dataset (the rows of a data
    file, or N_GENERATED points generated with scikit-learn), labels mapped to -1 / +1 and
    features min-max scaled to [-1, 1] over the whole dataset. Returns the training rows, the
    column names, the whole dataset (scaled the same way) and the training rows' indices in it
    (the other rows are the out-of-sample rows)."""
    if data in SKLEARN_DATASETS:
        X, labels = generate_sklearn(data, N_GENERATED, seed)
        names = [f'x{j + 1}' for j in range(X.shape[1])] + ['class']
    else:
        path = os.path.join(DATA_DIR, data + '.txt')
        with open(path) as f:
            names = [v.strip() for v in f.readline().strip().split(',')]
        arr = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)
        X, labels = arr[:, :-1], arr[:, -1]
    idx = np.random.default_rng(seed).choice(len(X), size=N, replace=False)

    classes = np.unique(labels)
    if len(classes) != 2:
        raise ValueError(f'expected 2 classes, found {len(classes)}: {classes}')
    y = np.where(labels == classes[1], 1.0, -1.0)
    if scale:
        lo, hi = X.min(axis=0), X.max(axis=0)
        X = 2 * (X - lo) / np.where(hi > lo, hi - lo, 1.0) - 1

    x_train = torch.tensor(X[idx], dtype=torch.float32)
    y_train = torch.tensor(y[idx], dtype=torch.float32).view(-1, 1)
    x_all = torch.tensor(X, dtype=torch.float32)
    y_all = torch.tensor(y, dtype=torch.float32).view(-1, 1)
    return x_train, y_train, names, x_all, y_all, idx


def out_of_sample_mask(n_total, idx):
    """Boolean mask of the rows not used for training."""
    mask = np.ones(n_total, dtype=bool)
    mask[idx] = False
    return mask


class ReLURegNet(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.hidden = nn.Linear(input_dim, hidden_dim, bias=True)   # w_k, b_k
        self.output = nn.Linear(hidden_dim, 1, bias=False)          # v_k
        self.relu = nn.ReLU()

    def forward(self, x):
        z = self.hidden(x)
        return self.output(self.relu(z)), z


def path_products(model):
    """|K| x (D+1) path weights v_k [w_k, b_k]."""
    W = torch.cat((model.hidden.weight, model.hidden.bias[:, None]), dim=1)
    return W * model.output.weight.view(-1, 1)


def lp_path_norm(model, p):
    return path_products(model).abs().pow(p).sum().item()


def count_nonzero(model):
    return int(path_products(model).abs().gt(EPS).sum().item())


def count_active_neurons(model):
    return int(path_products(model).abs().ge(EPS).any(dim=1).sum().item())


def zero_small_paths(model):
    """Set to exactly 0 the hidden weights and biases whose path weight is at most EPS,
    i.e. those not counted as nonzero."""
    with torch.no_grad():
        small = path_products(model).abs().le(EPS)
        model.hidden.weight[small[:, :-1]] = 0.0
        model.hidden.bias[small[:, -1]] = 0.0


def main():
    args = parse_args()
    p, K, N = args.p, args.K, args.N
    gamma, lambda_reg = LR, 0.0 if args.plain else LAMBDA
    if args.threads is not None:
        torch.set_num_threads(args.threads)

    torch.manual_seed(args.seed)
    x_train, y_train, names, x_all, y_all, idx = load_sample(args.data, N, args.seed)
    oos = torch.tensor(out_of_sample_mask(len(y_all), idx))
    D = x_train.shape[1]
    print(f'data={args.data}  N={N}  D={D}  K={K}  '
          f'{"plain (no sparsity step)" if args.plain else f"p={p}"}  '
          f'class balance (+1)={(y_train > 0).float().mean().item():.2f}')
    print(f'features: {", ".join(names[:-1])}  |  label: {names[-1]} (larger value -> +1)')
    print(f'best iterate checked every {EVAL_EVERY} epochs; stop: epoch >= max({STOP_MULT:g} x '
          f'e_best, e_best + {STOP_PATIENCE}), CPU budget {args.cpu_budget:g} s, at most '
          f'{args.epochs} epochs')

    model = ReLURegNet(D, K)
    opt = optim.Adam(model.parameters(), lr=gamma)
    criterion = nn.MSELoss()

    def train_metrics(m):
        with torch.no_grad():
            pred, _ = m(x_train)
            mse = criterion(pred, y_train).item()
            acc = (torch.sign(pred) == y_train).float().mean().item()
        return mse, acc, count_nonzero(m), count_active_neurons(m)

    def data_accs(m):
        """Accuracy on the whole dataset and on the out-of-sample rows."""
        with torch.no_grad():
            correct = (torch.sign(m(x_all)[0]) == y_all).view(-1)
        return correct.float().mean().item(), correct[oos].float().mean().item()

    history = {'epoch': [], 'mse': [], 'acc': [], 'spars': [], 'act': [], 'lp': []}
    best = None          # best iterate: key, epoch, CPU time, weights
    improvements = []    # [epoch, cpu s, train acc, spars, act, mse] at each new best
    stop_reason = 'epochs'
    cpu0, wall0 = time.process_time(), time.time()   # budget starts after loading the data

    for epoch in range(1, args.epochs + 1):
        # copies of the weights before the Adam step, for the reweighting below
        prev_V = model.output.weight.view(-1, 1).detach().clone()
        prev_W = torch.cat((model.hidden.weight, model.hidden.bias[:, None]), dim=1).detach().clone()

        opt.zero_grad()
        y_pred, _ = model(x_train)
        loss = criterion(y_pred, y_train)
        loss.backward()
        opt.step()

        if epoch > 5 and not args.plain:  # reweighted l1 update
            with torch.no_grad():
                prev_prod = prev_V * prev_W
                C = lambda_reg * gamma * p * prev_prod.abs().pow(p - 1)
                new_prod = path_products(model)
                u = torch.where(new_prod.abs() <= C, torch.zeros_like(new_prod),
                                new_prod - C * new_prod.sign())
                u_norms = torch.linalg.vector_norm(u, dim=1, ord=2)
                mask = u_norms >= EPS
                den = torch.sqrt(u_norms).masked_fill(~mask, 1.0)
                u_div = (u.abs() / den[:, None]).masked_fill(~mask[:, None], 0.0)

                model.output.weight.data = (torch.sqrt(u_norms).reshape(model.output.weight.shape)
                                            * torch.sign(model.output.weight.data))
                model.hidden.weight.data = (u_div[:, :-1].reshape(model.hidden.weight.shape)
                                            * torch.sign(model.hidden.weight.data))
                model.hidden.bias.data = (u_div[:, -1].reshape(model.hidden.bias.shape)
                                          * torch.sign(model.hidden.bias.data))

        stop = False
        if epoch % EVAL_EVERY == 0:
            mse, acc, spars, act = train_metrics(model)
            # fitted (all signs correct) beats unfitted; then fewer nonzeros, or before
            # any fit, higher training accuracy and then fewer nonzeros; ties keep the
            # earlier iterate
            key = (0, spars) if acc == 1.0 else (1, -acc, spars)
            if best is None or key < best['key']:
                cpu = time.process_time() - cpu0
                best = dict(key=key, epoch=epoch, cpu=cpu, state=copy.deepcopy(model.state_dict()))
                improvements.append([epoch, round(cpu, 3), acc, spars, act, mse])
            if epoch >= STOP_MULT * best['epoch'] and epoch >= best['epoch'] + STOP_PATIENCE:
                stop, stop_reason = True, 'rule'
            elif time.process_time() - cpu0 >= args.cpu_budget:
                stop, stop_reason = True, 'budget'

        if epoch % LOG_EVERY == 0 or epoch == 1 or epoch == args.epochs or stop:
            mse, acc, spars, act = train_metrics(model)
            lp = lp_path_norm(model, p)
            for key, val in zip(history, (epoch, mse, acc, spars, act, lp)):
                history[key].append(val)
            print(f'Epoch {epoch}:  MSE={mse:.2e}  train acc={acc:.3f}  '
                  f'spars={spars}  act={act}  lp={lp:.4f}')
        if stop:
            break

    cpu_seconds, wall_seconds = time.process_time() - cpu0, time.time() - wall0
    print(f'stopped at epoch {epoch} ({stop_reason}); CPU {cpu_seconds:.1f} s, wall {wall_seconds:.1f} s')

    # last iterate: accuracy on the whole dataset (training rows included) and on the rows
    # outside the training sample
    mse, acc, spars, act = train_metrics(model)
    full_acc, oos_acc = data_accs(model)
    last = dict(epoch=epoch, mse=mse, acc=acc, spars=spars, act=act, full_acc=full_acc,
                oos_acc=oos_acc)
    print(f'last iterate: train acc={acc:.3f} spars={spars} whole-dataset acc={full_acc:.3f} '
          f'({len(y_all)} points)  out-of-sample acc={round(oos_acc, 3)} ({int(oos.sum())} points)')

    best_out = None
    if best is not None:
        bm = ReLURegNet(D, K)
        bm.load_state_dict(best['state'])
        b_mse, b_acc, b_spars, b_act = train_metrics(bm)
        zeroed = copy.deepcopy(bm)
        zero_small_paths(zeroed)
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
              f'act={b_act} whole-dataset acc={b_full:.3f}  out-of-sample acc={round(b_oos, 3)}'
              f'{"  (zeroing tiny weights reverted)" if reverted else ""}')

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        # last weights in the MIP layout: W (D x K), b (K), v (K)
        weights = {'W': model.hidden.weight.detach().T.tolist(),
                   'b': model.hidden.bias.detach().tolist(),
                   'v': model.output.weight.detach().view(-1).tolist()}
        with open(args.out, 'w') as f:
            json.dump({'args': vars(args), 'D': D, 'features': names[:-1], 'label': names[-1],
                       'full_acc': full_acc, 'oos_acc': oos_acc,
                       'n_total': len(y_all), 'n_oos': int(oos.sum()),
                       'train_idx': [int(i) for i in idx],
                       'stop_reason': stop_reason, 'stop_epoch': epoch,
                       'cpu_seconds': cpu_seconds, 'wall_seconds': wall_seconds,
                       'last': last, 'best': best_out, 'improvements': improvements,
                       'history': history, **weights}, f, indent=1)
        print(f'saved metrics to {args.out}')


if __name__ == '__main__':
    main()
