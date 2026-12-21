# Gradient descent in train_classification.py

What the script does, step by step, given `--data`, `--N`, `--K`, `--seed` and either `--p` or
`--plain`. The constants are at the top of the script.

Libraries: NumPy for loading, sampling and scaling; PyTorch (CPU, float32) for the model and
training; scikit-learn only to generate `moons`, `circles` and `blobs`.

## 1. Data

1. **Seed:** `torch.manual_seed(seed)`. The seed also selects the sample.
2. **Load:**
   - A data file: `np.loadtxt(..., delimiter=',', skiprows=1)`. The last column is the label and
     the rest are features (D columns).
   - A generated dataset: `make_moons(noise=0)`, `make_circles(noise=0, factor=0.5)` or
     `make_blobs(centers=2, n_features=2, cluster_std=1)`, with 1000 points and
     `random_state=seed`.
3. **Sample:** `np.random.default_rng(seed).choice(n_rows, N, replace=False)`, not stratified by
   class.
4. **Labels:** the larger class value becomes +1 and the smaller −1.
5. **Scale:** each feature is min-max scaled to [−1, 1] over the whole dataset,
   x ← 2(x − min)/(max − min) − 1. A constant feature is left at −1.
6. **Tensors:** X is `float32` of shape (N, D) and y is `float32` of shape (N, 1). The whole
   sample is used at every step (full batch).

## 2. Network

f(x) = Σₖ vₖ · ReLU(wₖ·x + bₖ), k = 1…K

| Layer | PyTorch | Parameters | Initialization (PyTorch default) |
|---|---|---|---|
| hidden | `nn.Linear(D, K, bias=True)` | W (K×D), b (K) | U(−1/√D, 1/√D) |
| activation | `nn.ReLU()` | — | — |
| output | `nn.Linear(K, 1, bias=False)` | v (K) | U(−1/√K, 1/√K) |

There is no output bias and no output activation. The prediction is sign(f(x)).

**Path weights:** P_kj = vₖ · w̃_kj, where w̃ₖ = [wₖ, bₖ] has D + 1 entries. A path weight counts
as nonzero if |P_kj| > ε = 10⁻⁶; a neuron is active if some |P_kj| ≥ ε.

## 3. Training

- **Loss:** `nn.MSELoss()`, the mean of (f(xᵢ) − yᵢ)² over the N points.
- **Optimizer:** `optim.Adam(model.parameters(), lr=γ)` with γ = 0.01, betas (0.9, 0.999),
  eps 1e-8 and no weight decay. The Adam state is never reset.
- **Constants:** λ = 0.005 (0 with `--plain`), ε = 10⁻⁶, at most `--epochs` = 10⁷ epochs.

Each epoch does the following:

1. **Snapshot:** copies `prev_V = v` and `prev_W = w̃` are taken before the step.
2. **Adam step:** `zero_grad`, forward pass, MSE, `backward`, `step`.
3. **Proximal step** (when epoch > 5, and not with `--plain`), inside `torch.no_grad()`:
   - Q = |prev_V · prev_W| (elementwise, K × (D+1)): the path weights before the Adam step
   - C = λ · γ · p · Q^(p−1)
   - P = v · w̃, using the weights after the Adam step
   - u = 0 where |P| ≤ C, otherwise u = P − C · sign(P) (soft-thresholding)
   - nₖ = ‖uₖ‖₂ for each neuron k
   - vₖ ← sign(vₖ) · √nₖ
   - w̃_kj ← sign(w̃_kj) · |u_kj| / √nₖ, or 0 if nₖ < ε

   After this step, vₖ · w̃_kj = ±|u_kj| and |vₖ| = ‖w̃ₖ‖₂: each neuron's weight is split equally
   between its input and output layers. When p < 1, an entry with Q = 0 gets C = ∞ and stays 0
   for the rest of training. When p = 1, C = λγ for every entry.
4. **Best iterate** (every 100 epochs): the training accuracy (mean of sign(f) = y) and the
   number of nonzeros are measured. An iterate that fits every training point beats one that
   does not; among fitted iterates, fewer nonzeros win; before any fit, higher training
   accuracy, then fewer nonzeros. Ties keep the earlier iterate.
5. **Stop** (at the same checks): when epoch ≥ max(3 · e_best, e_best + 30 000), with e_best the
   epoch of the best iterate ("rule"), or when `--cpu_budget` seconds of CPU time (900 by
   default, counted after loading the data) are used ("budget").
6. **Log** every 1000 epochs, plus the first and last: MSE, training accuracy, nonzeros, active
   neurons and ℓᵖ path norm Σ|P_kj|ᵖ.

## 4. Result

The reported network is the best iterate, with the weights whose path weight is at most ε set to
exactly 0 (undone if that lowered the training accuracy). The JSON output has the best iterate
(`best`: epoch, CPU time, MSE, training, whole-dataset and out-of-sample accuracy, nonzeros,
active neurons, `W`, `b`, `v`), the last iterate (`last`), the improvements of the best iterate,
the logged history, the stop epoch and reason, and the training rows (`train_idx`).
