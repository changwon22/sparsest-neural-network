"""Bounds for a one-hidden-layer ReLU network with normalized output signs.

Pass the *training* matrix, without a bias column, in the units used by the
solver. See GLOBAL_BOUNDS.md for the two different guarantees and their proofs.
No optimizer or training run is needed.
"""
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import ceil, gcd, isqrt, nextafter, prod

import numpy as np


@dataclass(frozen=True)
class Bounds:
    w_bound: int | float
    b_bound: int | float
    objective_bound: int | None  # nonzero paths including biases, if guaranteed

    @property
    def heuristic(self):
        """The interpolation construction needs more neurons than available."""
        return self.objective_bound is None


def _sample(X, y, K, margin=None):
    """Merge repeated observations, preserving the exact input floats."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or not all(X.shape):
        raise ValueError('X must be a nonempty N by d matrix')
    if y.shape not in ((len(X),), (len(X), 1)):
        raise ValueError('expected one scalar target per row of X')
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError('X and y must be finite')
    if not isinstance(K, (int, np.integer)) or K < 1:
        raise ValueError('K must be a positive integer')
    y = y.ravel()
    X, idx, inv = np.unique(X, axis=0, return_index=True, return_inverse=True)
    if not np.array_equal(y[idx][inv.ravel()], y):
        raise ValueError('identical inputs have conflicting targets')
    y = y[idx]
    if margin is not None:
        if not np.isfinite(margin) or margin <= 0 or not np.all(np.abs(y) == 1):
            raise ValueError('a positive finite margin requires labels in {-1,+1}')
        y = y * float(margin)
    return X, y


def _upper_float(value):
    """Round a nonnegative rational outward. Keep very large bounds as integers."""
    try:
        f = float(value)
    except OverflowError:
        return ceil(value)
    return nextafter(f, float('inf')) if f < value else f


def compute_interpolation_bounds(X, y, K, *, different_targets=False, margin=None,
                                 allow_narrow=False):
    """Bounds for ONE exact interpolant, from the paper's finite-bounds lemma.

    The construction needs K >= the number of distinct inputs (except for
    constant targets). Its coefficient bounds need not preserve minimum sparsity.
    With different_targets=True, only separate pairs with different targets
    in the projection argument. See GLOBAL_BOUNDS.md for this refinement.
    For a positive hard margin, interpolate margin * y for labels in {-1, +1}.
    With allow_narrow=True, return the same coefficients for smaller K as a
    heuristic, with no path-count bound or guarantee of a fit.
    """
    X, y = _sample(X, y, K, margin)
    n, d = X.shape
    if np.all(y == y[0]):
        return Bounds(0, abs(float(y[0])), int(y[0] != 0))
    if K < n and not allow_narrow:
        raise ValueError(f'the interpolation lemma needs K >= {n} distinct inputs')
    # Evaluate separation exactly, including nearly coincident points.
    rows = [list(map(Fraction, row)) for row in X]
    pairs, delta = 0, float('inf')
    for i, j in combinations(range(n), 2):
        if different_targets and y[i] == y[j]:
            continue
        pairs += 1
        delta = min(delta, max(abs(a - b) for a, b in zip(rows[i], rows[j])))
    R = Fraction(np.abs(X).max())
    L = Fraction(np.abs(y).max())
    B = 8 * L * pairs / delta
    paths = 1 + (n - 1) * (d + 1) if K >= n else None
    return Bounds(_upper_float(B), _upper_float(d * R * B), paths)


def _integer_column(col):
    """Return scale c and squared norm of the primitive integer column c * col."""
    ratios = [float(x).as_integer_ratio() for x in col]
    denominator = max(q for _, q in ratios)  # all denominators are powers of two
    entries = [p * (denominator // q) for p, q in ratios]
    common = gcd(*entries) or 1
    return Fraction(denominator, common), sum((v // common)**2 for v in entries)


def _ceil_sqrt(q):
    """Exact ceiling of sqrt(q) for nonnegative rational q."""
    root = isqrt(q.numerator // q.denominator)
    return root + (root * root < q)


def _axis_sparsity(x, y, K):
    """Count paths in the paper's spline along a single input, if it fits."""
    u, first, inv = np.unique(x, return_index=True, return_inverse=True)
    targets = y[first]
    if not np.array_equal(targets[inv.ravel()], y):
        return None  # this projection merges different targets
    # A hinge is unnecessary if both incident slopes are zero. Either
    # orientation of the axis works, and knots at zero need no bias.
    counts = []
    for t, f in ((u, targets), (-u[::-1], targets[::-1])):
        changes = f[1:] != f[:-1]
        knots = t[:-1][changes | np.r_[False, changes[:-1]]]
        constant = int(f[0] != 0)
        if constant + len(knots) <= K:
            counts.append(constant + len(knots) + int(np.count_nonzero(knots)))
    return min(counts, default=None)


def compute_global_bounds(X, y, K, *, margin=None):
    """Bounds preserving at least one sparsest network, whenever feasible.

    By default require f(X) = y. For labels in {-1, +1}, passing a positive
    margin instead requires y * f(X) >= margin. K may be less than the number
    of samples. In that case the bounds alone do not establish feasibility.

    The determinant bound can exceed floating-point range. The returned
    coefficients in that case are arbitrary-precision Python integers.
    """
    X, y = _sample(X, y, K, margin)
    n, d = X.shape
    if np.all(y == y[0]):
        return Bounds(0, abs(float(y[0])), int(y[0] != 0))

    # An optimum needs at most n nonempty neurons and n paths per neuron.
    neurons = min(int(K), n)
    support = neurons * min(d + 1, n)
    if K >= n:
        # Only the path count of the paper's construction bounds the optimum.
        support = min(support, 1 + (n - 1) * (d + 1))
    for x in X.T:
        count = _axis_sparsity(x, y, K)
        if count is not None:
            support = min(support, count)
        # A feature proportional to a mixed-sign target gives a two-path
        # optimum via ReLU(a*x) - ReLU(-a*x), without any biases.
        if K >= 2 and y.min() < 0 < y.max() and np.any(x):
            i = np.flatnonzero(x)[0]
            a = Fraction(y[i]) / Fraction(x[i])
            if all(a * Fraction(t) == Fraction(z) for t, z in zip(x, y)):
                return Bounds(_upper_float(abs(a)), 0, 2)

    # At a vertex of the optimal support/activation polyhedron, a column
    # contributes at most once per sample (eliminate zero activations from
    # the output equations). Bound each Cramer numerator by Hadamard's
    # inequality. The nonzero integer denominator has magnitude at least 1.
    columns = [_integer_column(col) for col in X.T if np.any(col)]
    norms2 = [n] + [norm2 for _, norm2 in columns]  # include the bias column
    largest = sorted(norms2 * neurons, reverse=True)[:support - 1]
    rhs2 = sum(Fraction(t)**2 for t in y)
    factor2 = rhs2 * prod(largest)
    if n >= 4 and np.all(np.abs(X) == 1):
        # Within each neuron all columns coincide modulo two. Each column
        # after the first contributes a factor two to the determinant.
        factor2 /= 4 ** max(0, support - neurons)
    scale = max(c for c, _ in columns)
    return Bounds(_ceil_sqrt(scale**2 * factor2), _ceil_sqrt(factor2), support)
