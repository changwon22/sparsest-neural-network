"""Performance profiles of the MIP formulations (experiments 10-12): MILP4, MILP1 and MINLP1 in
every case. MILP2 and MILP3 are left out for now (see METHODS below).

One figure per case (N = 10, K = 5; N = 10, K = 10; N = 20, K = 5), saved as PNG and EPS.
Each figure is a cumulative count of instances over two joined x ranges:
  left,  CPU time 0-300 s:  instances solved to proven optimality within that time;
  right, gap from 0 %:      the count at 300 s plus the instances stopped by the time limit
                            with an optimality gap <= G. Instances with no solution are never
                            counted, so a curve can end below the number of instances.
Labels, in each curve's color: the number solved to optimality just left of the time-limit
boundary (spread apart vertically so that they never overlap), and the number with a solution
at the right end. The vertical axis has Y_HEADROOM above the number of instances, so that a
curve reaching it is not clipped.

Optimality gap = (UB - LB) / UB, with UB the objective (nonzero weights) and LB the lower bound
at the time limit, both from the run's JSON.

The recorded LB of MILP2, MILP3 and MILP4 (the k' enumeration of formulation._symmetry_loop) is
not a valid global bound when they stop at the time limit: they solve one subproblem per k'
(number of output weights equal to -1), a subproblem that hits the limit has used up the
budget, and the k' after it are never tried; the recorded LB ignores them. With
--loop_gap valid (default), their LB is therefore min(recorded LB, 2), where 2 is a bound that
holds for every k': fitting both labels exactly needs a nonzero parameter in a neuron with
v = +1 and in one with v = -1. With --loop_gap reported, the recorded LB is used as it is.
Whenever a run with a solution has no LB, the same bound of 2 is used.

Usage (from the repository root):
    python classification/plot_performance_profiles.py
    python classification/plot_performance_profiles.py --label milp="MILP (enumeration)" --label MINLP1=MINLP
    python classification/plot_performance_profiles.py --loop_gap reported --out_dir some/folder
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')

# ── customize here ────────────────────────────────────────────────────────────
# method key in runs.csv -> name shown in the plots (or use --label key=name)
LABELS = {'milp': 'MILP3', 'MILP2': 'MILP2', 'MILP4': 'MILP4', 'MILP5a': 'MILP5a',
          'MILP5b': 'MILP5b', 'MILP6': 'MILP6', 'MILP1': 'MILP1', 'MINLP1': 'MINLP1'}
# methods shown, in drawing and legend order; each method keeps its color in every figure
# (categorical palette slots 1-7, in the order the methods were added) and has its own line style.
# MILP2 and MILP3 ('milp') are left out (2026-12-07): their runs predate a change of the cutoff
# between k' subproblems in formulation._symmetry_loop and may improve when rerun. Add them back
# here to show them. MILP5b (experiment 15) is drawn once its runs exist (run_milp5.py
# --variant b). MILP5a (experiment 14) is left out (2026-12-10); add it back here to show it.
METHODS = ['MILP4', 'MILP5b', 'MILP1', 'MINLP1']
STYLE = {'milp': dict(color='#257de0', linestyle='-'),
         'MILP1': dict(color='#f47230', linestyle='--'),
         'MINLP1': dict(color='#00b894', linestyle='-.'),
         'MILP2': dict(color='#f2a600', linestyle=':'),
         'MILP4': dict(color='#ee7fac', linestyle=(0, (8, 2, 1, 2, 1, 2))),
         'MILP5a': dict(color='#008a17', linestyle=(0, (1, 1.2))),
         'MILP5b': dict(color='#6a4ce2', linestyle=(0, (4, 1.5, 1, 1.5))),
         'MILP6': dict(color='#ec4647', linestyle=(0, (6, 1.5)))}
# k' enumeration whose recorded LB is not valid at the time limit (MILP6 tries every subproblem,
# so its LB is valid and it is not listed)
LOOP = {'MILP2', 'milp', 'MILP4', 'MILP5a', 'MILP5b'}
# (N, K, folders holding the runs of the methods shown); each case shows the methods found there.
# MILP4: the reruns with the new cutoff (experiment 13) replace the runs of experiments 11-12.
# MILP5a / MILP5b: fixed folder names written by run_milp5.py; skipped while missing.
MILP5_FOLDERS = {(N, K): [f'compare_MILP5{v}_N{N}_K{K}' for v in 'ab']
                 for N, K in ((10, 5), (10, 10), (20, 5))}
CASES = [(10, 5, ['compare_20261205_134728', 'compare_20261206_115540_formulations_K5',
                  'compare_20261207_153431_MILP4rerun_N10_K5', *MILP5_FOLDERS[(10, 5)]]),
         (10, 10, ['compare_20261206_040848_K10', 'compare_20261206_115540_formulations_K10',
                   'compare_20261207_160214_MILP4rerun_N10_K10', *MILP5_FOLDERS[(10, 10)]]),
         (20, 5, ['compare_20261205_134728', 'compare_20261206_115540_formulations_K5',
                  'compare_20261207_164123_MILP4rerun_N20_K5', *MILP5_FOLDERS[(20, 5)]])]
TIME_LIMIT = 300.0
TRIVIAL_LB = 2.0
Y_HEADROOM = 0.04          # vertical axis ends at n x (1 + Y_HEADROOM)
OPT_LABEL_GAP = 0.055      # least vertical distance between the optimal-count labels (x n)
OPT_ABOVE_CLEAR = 1.0      # points between a curve's upper edge and its label's white box
                           # (draw_case opt_above)
INK, INK2, GRID = '#191919', '#666666', '#e5e5e5'
# run tag (run_compare.py --tag): read runs_<TAG>.csv and *_<TAG>.json, and append _<TAG> to the
# figure names; '' for the untagged runs. OUT_PREFIX: start of the figure names.
TAG = ''
OUT_PREFIX = 'performance_profile'
# legend placement in the time panel (matplotlib legend keywords); a caller can move it where no
# curve passes, e.g. dict(loc='lower right', bbox_to_anchor=(1, 0.12))
LEGEND_KW = dict(loc='upper left')


def _sfx(tag=None):
    tag = TAG if tag is None else tag
    return f'_{tag}' if tag else ''


def load_case(N, folders, loop_gap):
    """{method: list of (status, cpu_seconds, gap %, or None if no solution)} for one N, for
    the methods of METHODS found in the folders. A folder may be given as (folder, tag, methods):
    a run with another tag than TAG, of which only those methods are read (None: all). A run
    proven infeasible within its bounds (status NoSolution) has no solution: never counted."""
    runs = {}
    for item in folders:
        folder, tag, only = item if isinstance(item, tuple) else (item, None, None)
        sfx = _sfx(tag)
        if not os.path.exists(os.path.join(RESULTS, folder, f'runs{sfx}.csv')):
            continue                       # a folder not produced yet (e.g. MILP5 before its runs)
        with open(os.path.join(RESULTS, folder, f'runs{sfx}.csv'), encoding='utf-8') as f:
            for r in csv.DictReader(f):
                if int(r['N']) != N or r['method'] not in METHODS:
                    continue
                if only is not None and r['method'] not in only:
                    continue
                with open(os.path.join(RESULTS, folder, 'runs',
                                       f"{r['dataset']}_N{N}_s{r['seed']}_{r['method']}{sfx}.json")) as fj:
                    j = json.load(fj)
                gap = None
                if r['spars'] != '':                       # has a solution
                    ub, lb = float(j['objective']), j.get('LB')
                    lb = TRIVIAL_LB if lb is None else float(lb)
                    if r['method'] in LOOP and loop_gap == 'valid' and r['status'] != 'Optimal':
                        lb = min(lb, TRIVIAL_LB)
                    gap = max(0.0, (ub - lb) / ub * 100) if r['status'] != 'Optimal' else 0.0
                runs.setdefault(r['method'], {})[(r['dataset'], r['seed'])] = (
                    r['status'], float(r['cpu_seconds']), gap)
    methods = [m for m in METHODS if m in runs]
    samples = max((set(runs[m]) for m in methods), key=len)
    kept = []
    for m in methods:
        if set(runs[m]) == samples:
            kept.append(m)
        elif set(runs[m]) < samples:       # runs still in progress: leave the method out
            print(f'  N={N}: {m} has {len(runs[m])} of {len(samples)} instances; not drawn')
        else:
            raise SystemExit(f'N={N}: {m} does not cover the same {len(samples)} instances')
    return {m: list(runs[m].values()) for m in kept}, len(samples)


def steps(xs, x0, x1, y0=0):
    """Step-curve points for a cumulative count over sorted xs, from x0 to x1, starting at y0."""
    X, Y, y = [x0], [y0], y0
    for x in sorted(xs):
        X += [x, x]
        Y += [y, y + 1]
        y += 1
    return X + [x1], Y + [y]


def spread(ys, gap, lo, hi):
    """Label positions as close as possible to the sorted targets ys, at least gap apart and
    within [lo, hi]: labels that would collide are grouped, and each group is centered on the
    mean of its targets (so a group moves both up and down, not only up)."""
    groups = []                                   # [first position, targets]
    for y in ys:
        groups.append([y, [y]])
        while len(groups) > 1 and groups[-2][0] + gap * len(groups[-2][1]) > groups[-1][0]:
            last = groups.pop()
            groups[-1][1] += last[1]
            t = groups[-1][1]
            groups[-1][0] = sum(t) / len(t) - gap * (len(t) - 1) / 2
    out = []
    for start, t in groups:
        out += [start + gap * i for i in range(len(t))]
    # keep inside the axis, shifting the whole column if needed
    shift = max(0.0, lo - out[0]) if out else 0.0
    out = [y + shift for y in out]
    over = max(0.0, out[-1] - hi) if out else 0.0
    return [y - over for y in out]


def gap_range(data):
    """x range of the gap part: as far as the largest gap reached, rounded up to 10 %."""
    gaps = [g for m in data for s, c, g in data[m] if s != 'Optimal' and g is not None]
    return max(10.0, min(100.0, 10 * -(-max(gaps or [0]) // 10)))


def draw_case(ax_t, ax_g, data, n, labels, gmax, style=None, order=None, end_label_x=None,
              opt_above=False):
    """Curves and count labels of one case into a time panel ax_t (0 to TIME_LIMIT) and a gap
    panel ax_g (0 to gmax), with the vertical axis, grid and spines. style: line style per
    method (default STYLE); order: method order for ties between labels (default METHODS);
    end_label_x: x of the final counts (default 1 % of gmax past gmax, the axis end);
    opt_above: the optimal counts at the time limit sit on top of their curves (default:
    centered on them, the column kept inside the axis)."""
    style = style or STYLE
    order = order or METHODS
    end_label_x = gmax + 0.01 * gmax if end_label_x is None else end_label_x
    ends, n_opt = [], []
    for m in data:
        # "Solved" means status == 'Optimal' only, never cpu_seconds < TIME_LIMIT: a MILP6 run
        # can end early as TimeLimit (a subproblem stopped at its own limit, later ones finished
        # quickly, and the spare time is never given back), and it belongs to the gap range
        opt = [c for s, c, g in data[m] if s == 'Optimal']
        tl = [g for s, c, g in data[m] if s != 'Optimal' and g is not None]
        X, Y = steps([min(c, TIME_LIMIT) for c in opt], 0, TIME_LIMIT)
        ax_t.plot(X, Y, lw=2, **style[m], label=labels[m])
        X, Y = steps(tl, 0, gmax, y0=len(opt))
        ax_g.plot(X, Y, lw=2, **style[m])
        ends.append((Y[-1], m))
        n_opt.append((len(opt), m))
    # number solved to optimality, at x = time limit, just left of the boundary, in the curve's
    # color on an opaque white box (EPS has no transparency); labels are spread apart vertically
    # (spread()) so that they never overlap, the closest to its own curve as possible
    n_opt.sort(key=lambda e: (e[0], order.index(e[1])))
    box = dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none')
    if opt_above:
        # each label on top of its own curve: its white box starts OPT_ABOVE_CLEAR points above
        # the line's upper edge (half the 2 pt line width), the same in every plot; labels
        # that would collide are spread as below, but never pushed under their curve's level
        ys = spread([y for y, m in n_opt], OPT_LABEL_GAP * n, 0, n * (1 + Y_HEADROOM) - 0.08 * n)
        off = 1.0 + OPT_ABOVE_CLEAR + 0.15 * 8          # half line width + clearance + box pad
        for (y, m), ty in zip(n_opt, ys):
            ax_t.annotate(f'{y}', (TIME_LIMIT * 0.985, max(ty, y)), xytext=(0, off),
                          textcoords='offset points', ha='right', va='bottom', fontsize=8,
                          fontweight='bold', color=style[m]['color'], zorder=5, bbox=box)
    else:
        ys = spread([y for y, m in n_opt], OPT_LABEL_GAP * n, 0.03 * n,
                    n * (1 + Y_HEADROOM) - 0.03 * n)
        for (y, m), ty in zip(n_opt, ys):
            ax_t.text(TIME_LIMIT * 0.985, ty, f'{y}', ha='right', va='center', fontsize=8,
                      fontweight='bold', color=style[m]['color'], zorder=5, bbox=box)
    # final count of each curve (instances with a feasible solution) at its right end, in the
    # curve's color; one label per curve (equal counts are not merged, since each label has its
    # own color), kept apart vertically in the order of the counts
    placed = []
    for y, m in sorted(ends, key=lambda e: (e[0], order.index(e[1]))):
        ty = max(y, placed[-1] + 0.045 * n) if placed else y
        placed.append(ty)
        ax_g.annotate(f'{y}', (gmax, y), xytext=(end_label_x, ty), textcoords='data',
                      va='center', fontsize=9, fontweight='bold', color=style[m]['color'],
                      annotation_clip=False)

    for ax in (ax_t, ax_g):
        # headroom above n, so a curve that reaches n is drawn at full line width, not cut in
        # half by the axis edge
        ax.set_ylim(0, n * (1 + Y_HEADROOM))
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ('top',):
            ax.spines[side].set_visible(False)
    ax_t.spines['right'].set_visible(False)
    ax_g.spines['left'].set_color(INK2)          # the 300 s / 0 % boundary
    ax_g.spines['right'].set_visible(False)
    ax_g.tick_params(axis='y', length=0)


def plot_case(N, K, data, n, out_dir, labels):
    gmax = gap_range(data)
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                         'xtick.color': INK2, 'ytick.color': INK2})
    fig, (ax_t, ax_g) = plt.subplots(1, 2, sharey=True, figsize=(8, 4.2),
                                     gridspec_kw=dict(wspace=0, width_ratios=[1, 1]))
    draw_case(ax_t, ax_g, data, n, labels, gmax)
    ax_t.set_xlim(0, TIME_LIMIT)
    ax_t.set_xticks([TIME_LIMIT * i / 6 for i in range(7)])      # 0, 50, ..., 300 at 300 s
    ax_t.set_xticklabels([f'{TIME_LIMIT * i / 6:.3g}' for i in range(7)])
    ax_g.set_xlim(0, gmax)
    step = 10 if gmax <= 50 else 20
    ax_g.set_xticks([x for x in range(step, int(gmax) + 1, step)])
    ax_g.set_xticklabels([f'{x}%' for x in range(step, int(gmax) + 1, step)])
    ax_t.set_xlabel('CPU time (s)')
    ax_g.set_xlabel(f'optimality gap at the {TIME_LIMIT:g} s limit (0% at the boundary)')
    ax_t.set_ylabel(f'instances (of {n})')
    ax_t.legend(frameon=False, labelcolor=INK, **LEGEND_KW)
    fig.suptitle(f'N = {N}, K = {K}: solved to optimality, then optimality gap ≤ G',
                 color=INK, fontsize=11)
    fig.subplots_adjust(left=0.08, right=0.95, bottom=0.13, top=0.91)

    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f'{OUT_PREFIX}_N{N}_K{K}{_sfx()}')
    fig.savefig(stem + '.png', dpi=200)
    fig.savefig(stem + '.eps')
    plt.close(fig)
    return stem


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--label', action='append', default=[], metavar='METHOD=NAME',
                    help=f'rename a method in the plots; methods: {", ".join(METHODS)}')
    ap.add_argument('--loop_gap', '--milp3_gap', dest='loop_gap', choices=['valid', 'reported'],
                    default='valid', help='lower bound used for MILP2, MILP3 and MILP4 at the '
                                          'time limit (see above; default valid)')
    ap.add_argument('--out_dir', default=os.path.join(RESULTS, 'performance_profiles'))
    args = ap.parse_args()
    labels = dict(LABELS)
    for kv in args.label:
        k, _, v = kv.partition('=')
        if k not in labels:
            ap.error(f'--label {kv}: unknown method {k!r}')
        labels[k] = v

    for N, K, folders in CASES:
        data, n = load_case(N, folders, args.loop_gap)
        stem = plot_case(N, K, data, n, args.out_dir, labels)
        print(f'N={N} K={K} ({n} instances): ' + '; '.join(
            f"{labels[m]} optimal {sum(s == 'Optimal' for s, c, g in data[m])}, "
            f"time limit with solution {sum(s != 'Optimal' and g is not None for s, c, g in data[m])}, "
            f"no solution {sum(g is None for s, c, g in data[m])}" for m in data))
        print(f'  saved {stem}.png / .eps')


if __name__ == '__main__':
    main()
