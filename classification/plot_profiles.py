"""Performance-profile helpers for Fig. 2 (make_figures.py). Each block is a cumulative count of
instances over two joined x ranges:
  left,  CPU time 0-900 s:  instances solved to proven optimality within that time;
  right, gap from 0 %:      the count at 900 s plus the instances stopped by the time limit with
                            an optimality gap <= G. Instances with no solution are never counted,
                            so a curve can end below the number of instances.
Labels, in each curve's color: the number solved to optimality on top of its curve at the time
limit, and the number with a solution at the right end.

Optimality gap = (UB - LB) / UB, with UB the objective (nonzero weights) and LB the lower bound at
the time limit, both from the run's JSON (LB 2 if none was recorded: fitting both labels needs a
nonzero parameter in a neuron with v = +1 and in one with v = -1).
"""
import csv
import json
import os

import matplotlib
matplotlib.use('Agg')

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
TIME_LIMIT = 900.0
TRIVIAL_LB = 2.0
Y_HEADROOM = 0.04          # vertical axis ends at n x (1 + Y_HEADROOM)
OPT_LABEL_GAP = 0.055      # least vertical distance between the optimal-count labels (x n)
OPT_ABOVE_CLEAR = 1.0      # points between a curve's upper edge and its label's white box
INK, INK2, GRID = '#191919', '#666666', '#e5e5e5'


def load_case(N, folders, order):
    """{method: list of (status, cpu_seconds, gap %, or None if no solution)} for one N, methods
    in the drawing order `order`. folders: (folder relative to RESULTS, run tag, methods read
    there). A run proven infeasible within its bounds (status NoSolution) has no solution:
    never counted."""
    runs = {}
    for folder, tag, only in folders:
        with open(os.path.join(RESULTS, folder, f'runs_{tag}.csv'), encoding='utf-8') as f:
            for r in csv.DictReader(f):
                if int(r['N']) != N or r['method'] not in only:
                    continue
                with open(os.path.join(RESULTS, folder, 'runs',
                                       f"{r['dataset']}_N{N}_s{r['seed']}_{r['method']}_{tag}.json")) as fj:
                    j = json.load(fj)
                gap = None
                if r['spars'] != '':                       # has a solution
                    ub, lb = float(j['objective']), j.get('LB')
                    lb = TRIVIAL_LB if lb is None else float(lb)
                    gap = max(0.0, (ub - lb) / ub * 100) if r['status'] != 'Optimal' else 0.0
                runs.setdefault(r['method'], {})[(r['dataset'], r['seed'])] = (
                    r['status'], float(r['cpu_seconds']), gap)
    if set(runs) != set(order):
        raise SystemExit(f'N={N}: runs of {set(order) - set(runs)} missing')
    samples = max((set(v) for v in runs.values()), key=len)
    for m, v in runs.items():
        if set(v) != samples:
            raise SystemExit(f'N={N}: {m} does not cover the same {len(samples)} instances')
    return {m: list(runs[m].values()) for m in order}, len(samples)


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


def draw_case(ax_t, ax_g, data, n, labels, gmax, style, order, end_label_x):
    """Curves and count labels of one block into a time panel ax_t (0 to TIME_LIMIT) and a gap
    panel ax_g (0 to gmax), with the vertical axis, grid and spines. style: line style per
    method; order: method order for ties between labels; end_label_x: x of the final counts."""
    ends, n_opt = [], []
    for m in data:
        # "solved" means status == 'Optimal' only, never cpu_seconds < TIME_LIMIT: a MILP6 run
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
    # number solved to optimality at the time limit, on top of its curve: its white box (EPS has
    # no transparency) starts OPT_ABOVE_CLEAR points above the line's upper edge; labels that
    # would collide are spread apart, but never pushed under their curve's level
    n_opt.sort(key=lambda e: (e[0], order.index(e[1])))
    box = dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none')
    ys = spread([y for y, m in n_opt], OPT_LABEL_GAP * n, 0, n * (1 + Y_HEADROOM) - 0.08 * n)
    off = 1.0 + OPT_ABOVE_CLEAR + 0.15 * 8          # half line width + clearance + box pad
    for (y, m), ty in zip(n_opt, ys):
        ax_t.annotate(f'{y}', (TIME_LIMIT * 0.985, max(ty, y)), xytext=(0, off),
                      textcoords='offset points', ha='right', va='bottom', fontsize=8,
                      fontweight='bold', color=style[m]['color'], zorder=5, bbox=box)
    # final count of each curve (instances with a solution) at its right end, in the curve's
    # color, kept apart vertically in the order of the counts
    placed = []
    for y, m in sorted(ends, key=lambda e: (e[0], order.index(e[1]))):
        ty = max(y, placed[-1] + 0.045 * n) if placed else y
        placed.append(ty)
        ax_g.annotate(f'{y}', (gmax, y), xytext=(end_label_x, ty), textcoords='data',
                      va='center', fontsize=9, fontweight='bold', color=style[m]['color'],
                      annotation_clip=False)

    for ax in (ax_t, ax_g):
        # headroom above n, so a curve that reaches n is drawn at full line width
        ax.set_ylim(0, n * (1 + Y_HEADROOM))
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines['top'].set_visible(False)
    ax_t.spines['right'].set_visible(False)
    ax_g.spines['left'].set_color(INK2)          # the 900 s / 0 % boundary
    ax_g.spines['right'].set_visible(False)
    ax_g.tick_params(axis='y', length=0)
