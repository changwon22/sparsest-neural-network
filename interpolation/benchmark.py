"""ℓ^p-regularized benchmark: a sparse ReLU network f(x) = Σ_k v_k ReLU(w_k·x + b_k).

Adam on the MSE (or hinge loss), each step followed by a reweighted-ℓ¹ proximal step on
the path products v_k w_k.  Its solution gives the MIP its K, bounds and warm start.

    benchmark(id)                 feasible, p, W, v, w_Bound, b_Bound, v_Bound, K_bm, ...
    compute_benchmark_sparsity    one training run at fixed p
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class ReLURegNet(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.hidden = nn.Linear(input_dim, hidden_dim, bias=True)   # w_k, b_k
        self.output = nn.Linear(hidden_dim, 1, bias=False)          # v_k (no bias)
        self.relu   = nn.ReLU()

    def forward(self, x):
        z   = self.hidden(x)        # pre-activations [N, K]
        h   = self.relu(z)          # activations     [N, K]
        out = self.output(h)        # output          [N, 1]
        return out, z


# ── path-norm utilities ──────────────────────────────────────────────────────
def path_products(model, incl_bias=True):
    """Path products v_k w_kj, shape [K, d] (or [K, d+1] with v_k b_k as first column)."""
    W = (torch.cat((model.hidden.bias[:, None], model.hidden.weight), dim=1)
         if incl_bias else model.hidden.weight)
    V = model.output.weight.view(-1, 1)
    return W * V


def lp_path_norm(model, p, incl_bias=True):
    """ℓ^p path norm  Σ_k Σ_j |v_k w_kj|^p."""
    return path_products(model, incl_bias).abs().pow(p).sum().item()


def count_nonzero(model, eps=1e-6, incl_bias=True):
    """ℓ^0 path norm  Σ_k ||v_k w_k||_0  (Eq. 9)."""
    return int(path_products(model, incl_bias).abs().gt(eps).sum().item())


def count_active_neurons(model, eps=1e-6, incl_bias=True):
    """Number of neurons k with v_k w_k ≠ 0."""
    return int(path_products(model, incl_bias).abs().gt(eps).any(dim=1).sum().item())


# ── reweighted ℓ¹ proximal step ──────────────────────────────────────────────
@torch.no_grad()
def reweighted_l1_step(model, prev_prod, p, gamma, lambda_reg, eps=1e-6, incl_bias=True):
    """Soft-threshold the path products with weights C = λγp|prev|^(p-1), then split
    them back into balanced (v_k, w_k) with |v_k| = ||w_k||_2 = sqrt(||u_k||_2)."""
    C = lambda_reg * gamma * p * prev_prod.abs().pow(p - 1)   # zero paths get C = inf: stay zero

    new_prod = path_products(model, incl_bias)
    u = torch.where(new_prod.abs() <= C, torch.zeros_like(new_prod),
                    new_prod - C * new_prod.sign())

    u_norms = torch.linalg.vector_norm(u, dim=1, ord=2)
    mask    = u_norms >= eps                                   # neurons that survive
    den     = torch.sqrt(u_norms).masked_fill(~mask, 1.0)
    u_div   = (u.abs() / den[:, None]).masked_fill(~mask[:, None], 0.0)

    out_w, hid_w, hid_b = model.output.weight, model.hidden.weight, model.hidden.bias
    out_w.data = torch.sqrt(u_norms).reshape(out_w.shape) * out_w.data.sign()
    if incl_bias:
        hid_w.data = u_div[:, :-1].reshape(hid_w.shape) * hid_w.data.sign()
        hid_b.data = u_div[:, -1].reshape(hid_b.shape) * hid_b.data.sign()
    else:
        hid_w.data = u_div.reshape(hid_w.shape) * hid_w.data.sign()


# ── losses ───────────────────────────────────────────────────────────────────
def hinge_loss(out, s, margin=1.0):
    """mean max(0, margin - s_n f(x^n)): the soft version of the MIP's hard margin."""
    return torch.relu(margin - s * out).mean()


def _to_sign(y):
    """{0, 1} -> {-1, +1}; labels already in {-1, +1} are kept."""
    return torch.where(y > 0, torch.ones_like(y), -torch.ones_like(y))


# ── benchmark ────────────────────────────────────────────────────────────────
def compute_benchmark_sparsity(
    X, y, N, d,
    K=None,
    p=None,                 # ℓ^p exponent: 0.5 (regression) / 0.001 (classification)
    gamma=0.01,             # learning rate
    lambda_reg=None,        # regularization weight: 0.005 (regression) / 50 (classification)
    num_epochs=None,
    eps=1e-6,               # threshold for treating path products as zero
    incl_bias=True,         # include (and penalize) biases in the sparsity measure
    seed=None,
    verbose=False,
    log_every=5000,
    init_model=None,        # warm start: train a copy of this network instead of a fresh one
    classification=False,   # False: MSE on y.  True: hinge loss on s = 2y - 1 (y in {0,1})
    margin=1.0,             # classification only: the hinge-loss margin (MIP: s_n f >= margin)
    warmup=None,            # plain-Adam epochs before the ℓ^p step: 5 (regression) / 2000 (classification)
    n_restarts=None,        # random restarts, best kept: 1 (regression) / 10 (classification)
    dtype=torch.float32,    # torch.float64 for fits to ~1e-7
):
    """One training run: MSE (regression) or hinge loss (classification).

    Classification: the ℓ^p step starts after `warmup` plain epochs (a zeroed weight stays
    zero), and the best of `n_restarts` runs by (errors, nonzeros, loss) is kept.
    """
    if p is None:
        p = 0.001 if classification else 0.5
    if lambda_reg is None:
        lambda_reg = 50.0 if classification else 0.005
    if init_model is not None:
        K = init_model.hidden.out_features
    elif K is None:
        K = N
    if num_epochs is None:
        if classification:
            num_epochs = 10_000
        else:
            num_epochs = 5_000 if (N <= 20 and d <= 20) else 100_000
    if warmup is None:
        warmup = 0 if init_model is not None else (2_000 if classification else 5)
    if n_restarts is None:
        n_restarts = 1 if (init_model is not None or not classification) else 10

    x_tr = (torch.from_numpy(X) if isinstance(X, np.ndarray) else X).to(dtype)
    y_tr = (torch.from_numpy(y) if isinstance(y, np.ndarray) else y).to(dtype)
    if y_tr.ndim == 1:
        y_tr = y_tr.unsqueeze(1)
    s_tr = _to_sign(y_tr) if classification else None

    mse_loss = nn.MSELoss()
    criterion = (lambda out: hinge_loss(out, s_tr, margin)) if classification \
        else (lambda out: mse_loss(out, y_tr))

    if seed is not None and init_model is None:
        torch.manual_seed(seed)

    def train_once():
        if init_model is not None:
            model = copy.deepcopy(init_model).to(dtype)
        else:
            model = ReLURegNet(d, K).to(dtype)
        opt = optim.Adam(model.parameters(), lr=gamma)

        history = {'epoch': [], 'mse': [], 'loss': [], 'acc': [],
                   'sparsity': [], 'act': [], 'lp': []}

        @torch.no_grad()
        def record(epoch):
            y_pred, _ = model(x_tr)
            history['epoch'].append(epoch)
            history['mse'].append(mse_loss(y_pred, y_tr).item())
            history['loss'].append(criterion(y_pred).item())
            history['acc'].append(float((s_tr * y_pred > 0).float().mean().item())
                                  if classification else None)
            history['sparsity'].append(count_nonzero(model, eps, incl_bias))
            history['act'].append(count_active_neurons(model, eps, incl_bias))
            history['lp'].append(lp_path_norm(model, p, incl_bias))
            if verbose:
                fit = (f"hinge={history['loss'][-1]:.2e}, acc={history['acc'][-1]:.3f}"
                       if classification else f"MSE={history['mse'][-1]:.2e}")
                print(f"Epoch {epoch}:  p={p} ({fit}, "
                      f"spars={history['sparsity'][-1]}, act={history['act'][-1]}, "
                      f"lp={history['lp'][-1]:.4f})")

        for epoch in range(1, num_epochs + 1):
            # path products before the Adam step
            with torch.no_grad():
                prev_prod = path_products(model, incl_bias)

            opt.zero_grad()
            y_pred, _ = model(x_tr)
            criterion(y_pred).backward()
            opt.step()

            # no warm-up when warm-starting: Adam alone could revive pruned weights
            if epoch > warmup:
                reweighted_l1_step(model, prev_prod, p, gamma, lambda_reg, eps, incl_bias)

            if epoch % log_every == 0 or epoch == 1 or epoch == num_epochs:
                record(epoch)

        with torch.no_grad():
            out, _ = model(x_tr)
            n_err = int((s_tr * out <= 0).sum().item()) if classification else 0
        return model, history, (n_err, history['sparsity'][-1], history['loss'][-1])

    model = history = best_key = None
    for _ in range(n_restarts):
        cand, hist, key = train_once()
        if best_key is None or key < best_key:
            model, history, best_key = cand, hist, key

    sparsity       = history['sparsity'][-1]
    active_neurons = history['act'][-1]

    # bounds on |v_k w_ki|, |v_k b_k| (the MIP uses v_k in {-1,+1})
    with torch.no_grad():
        W  = model.hidden.weight
        b  = model.hidden.bias
        av = model.output.weight.view(-1).abs()
        w_bound = float((W * av[:, None]).abs().max().item())
        b_bound = float((b * av).abs().max().item())
        max_v   = float(av.max().item())

    if verbose:
        print(f"  w_bound={w_bound:.4f}, b_bound={b_bound:.4f}")

    return {
        'best_sparsity':       sparsity,
        'best_active_neurons': active_neurons,
        'best_mse':            history['mse'][-1],
        'best_loss':           history['loss'][-1],
        'train_acc':           history['acc'][-1],
        'train_errors':        best_key[0],
        'w_bound':             w_bound,
        'b_bound':             b_bound,
        'max_v_original':      max_v,
        'best_model':          model,
        'history':             history,
    }


# ── exact fit: normalization, residual, polishing ────────────────────────────
FIT_TARGET = 1e-7      # max |f(x^n) - y^n| target (Gurobi tolerance 1e-6)


def raw_network(model):
    """Trained network as numpy float64: w (d, K), b (K,), v (K,)."""
    with torch.no_grad():
        return (model.hidden.weight.detach().double().numpy().T.copy(),
                model.hidden.bias.detach().double().numpy().copy(),
                model.output.weight.detach().double().numpy().ravel().copy())


def normalized(model, eps=1e-6):
    """v_k -> sign(v_k), |v_k| folded into w_k, b_k.  Returns W (d+1, K) with row 0 = bias,
    v in {-1, +1}."""
    w, b, v = raw_network(model)
    W = np.vstack([b[None, :], w]) * np.abs(v)
    W[np.abs(W) <= eps] = 0.0
    return W, np.where(v < 0, -1.0, 1.0)


def max_residual(W, v, X, y):
    Xa = np.column_stack([np.ones(len(X)), X])      # column 0 multiplies the bias row
    return float(np.max(np.abs(np.maximum(Xa @ W, 0.0) @ v - y)))


def polish_fit(W, v, X, y, tol=FIT_TARGET, iters=50):
    """Gauss-Newton on the nonzero weights; zeros stay zero."""
    W = W.copy()
    S = W != 0
    Xa = np.column_stack([np.ones(len(X)), X])      # column 0 multiplies the bias row
    best = (max_residual(W, v, X, y), W.copy())
    for _ in range(iters):
        h = Xa @ W
        r = y - np.maximum(h, 0.0) @ v
        if np.max(np.abs(r)) <= tol or not S.any():
            break
        J = np.column_stack([v[k] * (h[:, k] > 0) * Xa[:, i] for i, k in np.argwhere(S)])
        W[S] += np.linalg.lstsq(J, r, rcond=None)[0]
        res = max_residual(W, v, X, y)
        if res < best[0]:
            best = (res, W.copy())
    return best[1], best[0]


def to_model(W, v):
    d, K = W.shape[0] - 1, W.shape[1]
    m = ReLURegNet(d, K).double()
    with torch.no_grad():
        m.hidden.weight.copy_(torch.from_numpy(W[1:].T.copy()))
        m.hidden.bias.copy_(torch.from_numpy(W[0].copy()))
        m.output.weight.copy_(torch.from_numpy(v[None, :].copy()))
    return m


# ── benchmark by instance id ─────────────────────────────────────────────────
FIT_TOL = 1e-6         # exact fit: max |f(x^n) - y^n| <= FIT_TOL (Gurobi FeasibilityTol)
BOUND_FACTOR = 2.0     # bound = max(BOUND_FACTOR * max |weight|, BOUND_FLOOR)
BOUND_FLOOR = 0.1


def benchmark(id, p_start=0.1, p_factor=0.5, p_min=0.005, p_max=1.0, epochs=20_000,
              max_epochs=160_000, lambda0=5e-5, seed=0, polish=True, verbose=True):
    """ℓ^p benchmark for instance `id`.

    Start at p = p_start.  After each run, the network is feasible if it fits exactly:
        feasible     keep it; p *= p_factor, continuing from it (stop below p_min)
        infeasible   train longer at the same p (epochs doubled, up to max_epochs);
                     then stop if a feasible network exists, else p /= p_factor (up to p_max;
                     after a feasible fit there, smaller p that already failed are not retried)

    Returns a dict:
        feasible, p, W, v   last feasible network (else the closest fit); W (d+1, K_bm),
                            row 0 = bias, v in {-1,+1}^K_bm, used neurons only
        w_Bound, b_Bound, v_Bound, K_bm
        nonzeros, max_residual, epochs, runtime, history (one entry per run)
    """
    from instances import get
    inst = get(id)
    X, y = inst.X, inst.y
    N, d = X.shape
    t0 = time.time()
    torch.manual_seed(seed)                      # all randomness comes from `seed`
    torch.use_deterministic_algorithms(True)

    best = closest = None
    history, failed = [], []                             # failed: p values with no feasible fit
    p, init, trained, n = p_start, None, 0, epochs
    while True:
        r = compute_benchmark_sparsity(X, y, N, d, p=p, lambda_reg=lambda0 / p, num_epochs=n,
                                       seed=seed, init_model=init, dtype=torch.float64,
                                       log_every=n)
        trained += n
        W, v = normalized(r["best_model"])
        if polish:
            W, _ = polish_fit(W, v, X, y)
        res = max_residual(W, v, X, y)
        step = dict(p=p, epochs=trained, max_residual=res, nonzeros=int(np.sum(W != 0)),
                    feasible=res <= FIT_TOL)
        history.append(step)
        if verbose:
            print(f"  p={p:<8g} epochs={trained:<7} max residual={res:.1e}  "
                  f"nonzeros={step['nonzeros']:<4} {'feasible' if step['feasible'] else 'infeasible'}")
        if closest is None or res < closest[0]["max_residual"]:
            closest = (step, W, v)

        if step["feasible"]:
            best = (step, W, v)
            p *= p_factor
            if p < p_min or any(np.isclose(p, f) for f in failed):
                break
            init = to_model(W, v) if polish else r["best_model"]
            trained, n = 0, epochs
        elif trained < max_epochs:
            init = r["best_model"]                       # continue training
            n = min(trained, max_epochs - trained)
        elif best is not None:
            break
        else:
            failed.append(p)
            p /= p_factor
            if p > p_max:
                break
            init, trained, n = None, 0, epochs

    step, W, v = best if best is not None else closest
    used = np.any(W != 0, axis=0)
    W, v = W[:, used], v[used]
    return dict(
        feasible=best is not None, p=step["p"], W=W, v=v,
        w_Bound=max(BOUND_FACTOR * float(np.max(np.abs(W[1:]), initial=0.0)), BOUND_FLOOR),
        b_Bound=max(BOUND_FACTOR * float(np.max(np.abs(W[0]), initial=0.0)), BOUND_FLOOR),
        v_Bound=BOUND_FACTOR * 1.0,                      # v is normalized to {-1, +1}
        K_bm=int(used.sum()), nonzeros=step["nonzeros"], max_residual=step["max_residual"],
        epochs=step["epochs"], runtime=time.time() - t0, history=history)


if __name__ == "__main__":
    import sys
    id = int(sys.argv[1]) if len(sys.argv) > 1 else 1     # python benchmark.py 1
    r = benchmark(id)
    print(f"id {id}: feasible={r['feasible']}  p={r['p']:g}  nonzeros={r['nonzeros']}  "
          f"K_bm={r['K_bm']}  w_Bound={r['w_Bound']:.3g}  b_Bound={r['b_Bound']:.3g}")
