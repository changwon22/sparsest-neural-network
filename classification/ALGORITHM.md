# Algorithm in train_classification.py

What the script does, step by step, given a dataset and `--p`, `--K`, `--N`. Default values are shown. Every one can be changed from the command line (see `python train_classification.py --help`).

Libraries: NumPy for loading, sampling and scaling; PyTorch (CPU, float32) for the model and training; scikit-learn only to generate `moons` / `circles` / `blobs`.

## 1. Data

1. **Seed:** `torch.manual_seed(seed)` with seed = 20. The seed also selects the sample.
2. **Load:**
   - A text file: `np.loadtxt(..., delimiter=',')`, skipping the header row if there is one. The last column is the label and the rest are features (D columns).
   - A generated dataset: `sklearn.datasets.make_moons` / `make_circles` / `make_blobs(centers=2)` with `n_samples=N` and `random_state=seed`.
3. **Sample** (text files only): `np.random.default_rng(seed).choice(n_rows, N, replace=False)`. The sample is not stratified by class.
4. **Labels:** the larger class value becomes +1 and the smaller becomes −1.
5. **Scale:** each feature is min-max scaled to [-1, 1], x ← 2(x − min)/(max − min) − 1. For a file, min and max come from the whole file. For generated data, they come from the N points. A constant feature is left at −1.
6. **Tensors:** X is `float32` of shape (N, D) and y is `float32` of shape (N, 1). The whole sample is used at every step (full batch).

## 2. Network

f(x) = Σₖ vₖ · ReLU(wₖ·x + bₖ), k = 1…K

| Layer | PyTorch | Parameters | Initialization (PyTorch default) |
|---|---|---|---|
| hidden | `nn.Linear(D, K, bias=True)` | W (K×D), b (K) | U(−1/√D, 1/√D) for W and b |
| activation | `nn.ReLU()` | — | — |
| output | `nn.Linear(K, 1, bias=False)` | v (K) | U(−1/√K, 1/√K) |

There is no output bias and no output activation. The prediction is sign(f(x)).

**Path weights:** P_kj = vₖ · w̃_kj, where w̃ₖ = [wₖ, bₖ] has D + 1 entries. With `--no_bias_sparsity`, w̃ₖ = wₖ and has D entries.

## 3. Training

- **Loss:** `nn.MSELoss()`, the mean of (f(xᵢ) − yᵢ)² over the N points.
- **Optimizer:** `optim.Adam(model.parameters(), lr=γ)` with γ = 0.01, betas (0.9, 0.999), eps 1e-8 and no weight decay. The Adam state is never reset.
- **Constants:** λ = 0.005 (`--lambda_reg`), ε = 1e-6 (`--eps`), 100 000 epochs.

Each epoch does the following:

1. **Snapshot:** `prev_V = v` and `prev_W = w̃` are recorded before the step. By default (`--snapshot_fix`) these are real copies. See [Snapshot of the old weights](#snapshot-of-the-old-weights) for `--no_snapshot_fix`.
2. **Adam step:** `zero_grad`, forward pass, MSE, `backward`, `step`.
3. **Proximal step** (only when epoch > 5), inside `torch.no_grad()`:
   - Q = |prev_V · prev_W| (elementwise, K × (D+1)): the path weights before the Adam step
   - C = λ · γ · p · Q^(p−1)
   - P = v · w̃, using the weights after the Adam step
   - u = 0 where |P| ≤ C, otherwise u = P − C · sign(P) (soft-thresholding)
   - nₖ = ‖uₖ‖₂ for each neuron k
   - vₖ ← sign(vₖ) · √nₖ
   - w̃_kj ← sign(w̃_kj) · |u_kj| / √nₖ, or 0 if nₖ < ε
   - The new weights are written directly to `.data`.

   After this step, vₖ · w̃_kj = ±|u_kj| and |vₖ| = ‖w̃ₖ‖₂: each neuron's weight is split equally between its input and output layers. When p < 1, an entry with Q = 0 gets C = ∞ and stays 0 for the rest of training. When p = 1, C = λγ for every entry.
4. **Log** every 5000 epochs, plus the first and last: MSE, training accuracy (mean of sign(f) = y), nonzeros (|P_kj| > ε), active neurons (some |P_kj| ≥ ε) and ℓᵖ path norm Σ|P_kj|ᵖ.

## Snapshot of the old weights

The reweighting is meant to use the path weights from before the Adam step: Q = |old v · old w̃|. Two options control how the snapshot is taken:

| Option | Snapshot | Q uses |
|---|---|---|
| `--snapshot_fix` (default) | `.detach().clone()` of both v and w̃ | old v × old w̃, as intended |
| `--no_snapshot_fix` | as in the original `high_d.ipynb` | new v × old w̃; new v × new w with `--no_bias_sparsity` |

In the original code, `prev_V` is a *view* of the output weights, so Adam's in-place step also changes it. `prev_W` happens to be a copy only when biases are included, because `torch.cat` allocates a new tensor. Use `--no_snapshot_fix` only to reproduce the notebook or runs made before this option existed.