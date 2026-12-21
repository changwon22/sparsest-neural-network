# Coefficient bounds for sparse ReLU classifiers

Choose one of two options to compute weight and bias bounds from the training
sample. Both override manual bounds and make **one attempt**, even if the
solver finds no solution and time remains. With neither option, the usual
manual bounds and ×10 retries apply.

- `--refinedbounds` uses only opposite-label pairs. It guarantees a fit for
  $K$ at least the number of distinct training inputs, and for constant labels
  at any width. For narrower networks with mixed labels, the solver uses the
  same coefficients as a **heuristic** and omits the path-count cap.
  At any width the bounds can exclude every sparsest network, so
  `Optimal` applies only within the model bounds.
- `--globalbounds` preserves the minimum path count whenever the sample is
  feasible at the requested width.

These guarantees concern the mathematical model. Solver tolerances and time
limits still apply.

Run from the repository root.

```bash
venv/bin/python classification/milp_classification.py --data acute-inflam-nephritis \
    --N 10 --seed 20 --K 5 --formulation MILP6 --threads 1 --exact --refinedbounds
venv/bin/python classification/run_compare.py --datasets banknote-authentication --Ns 10 \
    --n_seeds 1 --K 10 --formulations MILP1 MILP6 --ps --no_plain --refinedbounds
venv/bin/python classification/run_thursday.py --refinedbounds --steps run
```

The last command schedules all 920 MIP runs. `run_compare.py` appends `REFINED`
to the tag. Thursday uses `classification/results/CPAIOR/THURSDAY_REFINED/` for all steps.
Substitute `--globalbounds` in any command for the `GLOBAL` tag and
`THURSDAY_GLOBAL/` directory. Use the same options and output directory to
resume a batch. Use different directories for different widths.

To regenerate the 230-row table without running Gurobi, use
`venv/bin/python classification/report_global_bounds.py`. The Markdown table and CSV
go to `classification/results/CPAIOR/bounds/`. The table marks heuristic values.
A large number does not imply that the sample requires large weights.

## Example with a large gap

On `acute-inflam-nephritis`, seed 20, $N=10$, $K=5$, MILP6 found a
three-path optimum with maximum weight and bias magnitudes **both 1**.
With features scaled to $[-1,1]$, its output is
$\operatorname{ReLU}(x_{\rm lumbar}+x_{\rm pushing})-\operatorname{ReLU}(1)$.

The minimum distance between distinct inputs is about 0.13333. Both
members of the closest pair have label $-1$. The closest opposite-label
pair is 2 apart. At $K=10$ the paper's construction below gives
$W\approx2700$ and $B\approx16200$. Considering just the 16 opposite-label
pairs gives $W=64$ and $B=384$. The first command above uses these values
at $K=5$ and flags them as heuristic. At $K=10$ the same values guarantee a fit.

The separate determinant argument below gives $W\approx2.05\cdot10^{50}$
at $K=5$. A spline on temperature gives an upper bound of nine paths.
The scaled `float32` temperatures need a factor $2^{26}$ to become
integers. The resulting column has Euclidean norm about $1.2503\cdot10^8$.
The proof allows a temperature weight in **all five neurons**, three more
columns of norm $\sqrt{10}$ in the numerator and a right-hand side of
norm $\sqrt{10}$. It uses only 1 as a lower bound on the absolute
nonzero determinant. Hence

$$
 B \approx (1.2503\cdot10^8)^5(\sqrt{10})^4
   \approx 3.06\cdot10^{42},\qquad W \approx 2^{26} B.
$$

The optimal network above ignores temperature entirely. Even the encoding
matters. Scaling the source temperatures as exact decimals would require
a factor of 30 and give $30\cdot100\cdot3124^{5/2}\approx1.64\cdot10^{12}$
for the same nine-path estimate. The solver actually receives the rounded
values, so its guarantee uses those values.

## Two different guarantees

[global_bounds.py](global_bounds.py) takes the training matrix **without**
the bias column, after any scaling, and a vector of targets. It merges exact
duplicate inputs with identical targets and rejects conflicting duplicates.
The solver still uses the original rows. Write $n$ for the number of distinct
inputs and $d$ for the number of features. Both functions return `Bounds`
with fields `w_bound`, `b_bound` and `objective_bound`. Bias paths count.

### A feasible interpolant

`compute_interpolation_bounds(X, y, K)` implements the lemma “Finite bounds
for exact interpolation” in Section 3 and Appendix A of
`../Maximizing-Sparsity-in-NN-with-MIP/doc/submission/paper.tex`.
Let $L=\max_i|y_i|$, $R=\max_{ij}|X_{ij}|$,
$\Delta=\min_{i<j}\|x_i-x_j\|_\infty$. For $K\ge n$, the paper gives

$$
 W=4Ln(n-1)/\Delta,\qquad B=dRW,\qquad
 s^*\le 1+(n-1)(d+1).
$$

The path count follows from one constant bias and at most $n-1$ hinges
with at most $d+1$ paths each. A constant target needs at most one bias
regardless of width.

**Refinement.** Passing `different_targets=True` restricts the union bound
in the appendix to the $Q$ pairs with unequal targets. Let $\Delta_\pm$ be
their minimum distance. For a uniform projection vector in $[-1,1]^d$,
the probability that any such projected pair is closer than
$\eta=\Delta_\pm/(2Q)$ is at most $Q\eta/\Delta_\pm=1/2$.
Exact projection ties have probability zero. Adjacent equal targets
have zero slope regardless of distance. The remaining slopes have
magnitude at most $2L/\eta$, giving $W=8LQ/\Delta_\pm$ and $B=dRW$.
This refinement has the same width requirement. For a hard margin $m>0$,
pass `margin=m` to interpolate $m y_i$ and scale both bounds by $m$.
The driver passes `allow_narrow=True` to use the formula below the required
width. The function then returns `heuristic=True` and `objective_bound=None`.
The default still rejects such widths.

**Why these boxes can exclude every optimum.** Take $e=1/1024$ and four
points $(-e,-1),(-e,1),(e,0),(e,1/2)$ with labels $-1,-1,1,1$.
The paper gives $W=96$, $B=192$. But
$\operatorname{ReLU}(1024x_1)-\operatorname{ReLU}(-1024x_1)$ fits with
the minimum possible two paths. Any two-path fit needs one path of each
output sign. The positive path cannot use $x_2$ because it must contribute
at $(e,0)$. The negative path cannot use $x_2$ because it must contribute
at both signs of $x_2$. At least one path must therefore use $x_1$ and have
magnitude at least 1024. The regression test solves both boxes.

### Bounds preserving an optimum

`compute_global_bounds(X, y, K)` uses the following additional argument.
It also covers $K<n$ and, with `margin=m`, the inequalities $y_i f(x_i)\ge m$
for $y_i\in\{-1,+1\}$ and $m>0$. For these inequalities use $m y_i$ as
the spline targets and as the right-hand sides of tight output rows.
All statements about an optimum assume feasibility at this $K$.

1. Absorb each output magnitude into its incoming coefficients by positive
   homogeneity. Output signs now belong to $\{-1,1\}$. In a sparsest fit
   there are at most $h=\min(K,n)$ nonempty neurons. Otherwise their signed
   output vectors on the sample are linearly dependent. Move the neuron
   multipliers from all ones along a dependence until the first reaches
   zero, preserving nonnegativity and deleting paths. Similarly each
   neuron has at most $n$ nonzero coefficients. A dependence among its
   augmented input columns would let one coefficient be set to zero
   while preserving every preactivation.
2. Thus $s^*\le S=h\min(d+1,n)$. Tighten $S$ by the paper's path count
   when applicable. Also try each individual feature as a projection in
   both directions. Merge ties if their targets agree. Count only knots
   with an adjacent nonconstant segment, omit a bias at a zero knot and
   omit a zero constant. Use this count only if the spline fits in $K$ neurons.
   A mixed-sign target proportional to one feature admits an explicit
   two-path optimum at $K\ge2$.
3. Fix the support of a sparsest fit, the signs of its coefficients, output
   signs and the ReLU activation pattern. Use closed inequalities for the
   signs and eliminate activations. The remaining polyhedron is nonempty
   and pointed because it lies in an orthant. Take a vertex. No supported
   coefficient can vanish there by minimality, so coefficient sign rows
   are slack. The tight rows consist of output equations and zero
   preactivations. Subtract any zero preactivation contributions from
   the output rows using the corresponding tight rows. This preserves
   rank and each coefficient now appears **at most once per sample**.
   Select $s^*$ independent rows.
4. Scale each nonzero augmented input column $j$ by a positive rational
   $c_j$ to get a primitive integer column $a_j$ (bias scale 1). In the
   square system the associated unknown is $w_{jk}/c_j$. The determinant
   is a nonzero integer. By Cramer's rule and Hadamard's inequality, let
   $P$ be the product of the largest $S-1$ column norms $\|a_j\|_2$,
   each available $h$ times. Using all available factors if fewer suffice
   is safe since each is at least one. The right-hand side has norm at
   most $\|y\|_2$. Thus $B=\|y\|_2P$ and $W=B\max_{j\ne0} c_j$ suffice.
   Computation uses exact rational arithmetic on the supplied floats
   with outward rounding.
5. If every feature is $\pm1$, columns of a neuron coincide modulo two.
   Subtract its first column from each other column. The determinant is
   divisible by $2^{\max(0,s^*-h)}$. For $n\ge4$ the bound
   $n^{(s-1)/2}/2^{\max(0,s-h)}$ is nondecreasing in $s$, so we can divide
   the estimate at $S$ by $2^{\max(0,S-h)}$.

## Solver interpretation

With either computed option, MINLP1 uses $|v_k|\le1$. The model imposes
the path-count upper bound when available and uses
native indicators for the ReLU split, sparsity and MILP1 output product.
Variable bounds are rounded outward. Bounds through $10^4$ enter the
initial model directly. Larger finite bounds are enforced at integer
candidates by a lazy-constraint callback. This numerical choice keeps
very large coefficients out of the initial relaxation. For example,
with direct bounds of 6,031,566 on `balloons-adult-and-stretch` (seed 20,
$K=5$, margin 2), Gurobi 14 reported an objective of four even though
its returned network had just three paths. The callback version found
and proved the three-path solution.

Gurobi treats bounds at or above
$10^{20}$ as infinite, so those individual domains remain unrestricted.
For global bounds this relaxation retains the minimum path count because
the original unbounded problem already has an optimum in the calculated
box. For refined bounds, relaxing a domain can change that count. The
indicator formulation can change run times and numerical behavior relative
to the original experiments.

The JSON `refined_bounds` or `global_bounds` records the mathematical
bounds. Values at or above $10^{308}$ are decimal strings. `attempts`
records the actual model bounds with `null` for unrestricted domains.
An attempt without a solution has `UB` set to `null`. The top-level
`objective` is also `null` if the solve ends without a solution.
For refined runs, `refined_bounds.heuristic` flags samples outside the
interpolation guarantee. The comparison CSV records the same flag as
`refined_heuristic` (1 or 0), and the summary counts flagged MIP runs.
