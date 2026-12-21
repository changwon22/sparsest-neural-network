"""Scatter plots of a gradient descent (GD) method (x) vs. a MIP formulation (y), one column per
case (N = 10, K = 5; N = 10, K = 10; N = 20, K = 5), each figure saved in PNG and EPS. The y
method is Y_METHOD: MILP5b (experiment 15) since 2026-12-10, before that MILP4. GD = experiments
8 (K = 5) and 9 (K = 10), same samples. The description below says MILP4 for the y method.

Figures (FIGURES below; --figure picks one, default all):
  plain    plain GD (no sparsity step) in every column
           -> scatter_plots_plainGD_<Y_METHOD>_sparsity_accuracy
  best_p   the sparsified GD with the best mean out-of-sample accuracy over p > 0 in each case:
           p = 1 at K = 5 (0.701 at N = 10, 0.731 at N = 20), p = 0.7 at K = 10 (0.744); the
           same p are best on the samples MILP5b fits (0.711, 0.763, 0.768)
           -> scatter_plots_bestpGD_<Y_METHOD>_sparsity_accuracy
The x method may differ per column; its name is in that column's axis label, title and summary.

Fill convention, for circles (top row) and diamonds (bottom row), by which model fits its
training sample (red = MILP4 does not fit, blue otherwise):
  filled            both fit
  top half filled   only MILP4 (the y method) fits
  right half filled only GD (the x method) fits (red)
  empty             neither fits (red)
MILP4 produces a model only when it fits; GD always produces one (its best iterate), fitted or not.
A missing model is drawn at a special "None" coordinate at the worst end of the scale.

Top row, log scale: sparsity (nonzero weights and biases; fewer is better). "None" is drawn as a
very large value, beyond the largest count.
  better = the only one that fits, or, both fitting, fewer nonzeros; tie = the same number with
  both fitting, or neither fits.
Bottom row, linear scale: out-of-sample accuracy (more is better). "None" is drawn below the
lowest accuracy.
  better = higher accuracy (whether or not the model fits), or having a model when the other has
  none; tie = the same accuracy.
Each distinct pair of values (with its fill) is one mark, with the number of instances beside it
when above 1. Below each plot: one line per category (MILP4 better, Tie, GD better, and Only GD
fits, the last taken out of the other three, with a red bar) with the marks it counts, a bar
proportional to the count (same scale in every plot) and the count.

Usage (from the repository root):
    python classification/plot_scatter_gd_milp4.py                    # both figures
    python classification/plot_scatter_gd_milp4.py --figure best_p
    python classification/plot_scatter_gd_milp4.py --label MILP4="MILP (ours)" --out_dir some/folder
"""
import argparse
import csv
import math
import os
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')

# ── customize here ────────────────────────────────────────────────────────────
# the MIP formulation on y: MILP5b (experiment 15) since 2026-12-10, before that MILP4 (the
# experiment-13 reruns, folders below kept so it can be switched back)
Y_METHOD = 'MILP5b'
Y_LABEL = 'MILP5b'                      # or --label MILP5b=...
GD_K5, GD_K10 = 'compare_20261205_134728', 'compare_20261206_040848_K10'
Y_FOLDERS = {'MILP5b': {(10, 5): 'compare_MILP5b_N10_K5', (10, 10): 'compare_MILP5b_N10_K10',
                        (20, 5): 'compare_MILP5b_N20_K5'},
             'MILP4': {(10, 5): 'compare_20261207_153431_MILP4rerun_N10_K5',
                       (10, 10): 'compare_20261207_160214_MILP4rerun_N10_K10',
                       (20, 5): 'compare_20261207_164123_MILP4rerun_N20_K5'}}
MILP4 = Y_FOLDERS[Y_METHOD]             # folders of the y method per (N, K)
# per figure: output name, the x method's name in the legends, and per column
# (N, K, x method key in runs.csv, x name in that column, x folder). The best sparsified GD
# (p > 0) by mean out-of-sample accuracy was rechecked for MILP5b on 2026-12-10: p = 1 at K = 5
# and p = 0.7 at K = 10, over all samples and over the samples MILP5b fits alike.
FIGURES = {
    'plain': dict(out=f'scatter_plots_plainGD_{Y_METHOD}_sparsity_accuracy', legend_x='plain GD',
                  cases=[(10, 5, 'plain', 'plain GD', GD_K5),
                         (10, 10, 'plain', 'plain GD', GD_K10),
                         (20, 5, 'plain', 'plain GD', GD_K5)]),
    'best_p': dict(out=f'scatter_plots_bestpGD_{Y_METHOD}_sparsity_accuracy', legend_x='GD',
                   cases=[(10, 5, 'p=1', 'GD p = 1', GD_K5),
                          (10, 10, 'p=0.7', 'GD p = 0.7', GD_K10),
                          (20, 5, 'p=1', 'GD p = 1', GD_K5)]),
}
SPARS_NONE_FACTOR = 2.0     # sparsity (log): "None" at this factor x the largest count
ACC_NONE_GAP = 0.12         # accuracy: "None" this far below the lowest axis value
MARK = '#257de0'
RED = '#ec4647'             # marks where the y method (MILP4) does not fit, and their bar
INK, INK2, GRID = '#191919', '#666666', '#e5e5e5'
BAR_FULL = 115              # count drawn as a full-length bar: the same scale in every plot
BAR_X0, BAR_LEN = 0.62, 0.26
TIGHT = False               # save cropped to the content (thin border): nothing cut at the edges


def cap(s):
    """First letter upper case (axis titles, summary lines and legend entries), except when the
    first word is a name with its own capitalization, such as eMILP."""
    first = s.split(' ', 1)[0]
    if any(c.isupper() for c in first[1:]):
        return s
    return s[:1].upper() + s[1:]


def load(N, folder, method):
    """{(dataset, seed): (fits?, nonzeros or None, out-of-sample accuracy or None)}"""
    out = {}
    # runs.csv, or the run's tagged table (runs_<TAG>.csv, e.g. the CPAIOR runs) when it is
    # the only one in the folder
    path = os.path.join(RESULTS, folder, 'runs.csv')
    if not os.path.exists(path):
        tagged = [f for f in os.listdir(os.path.join(RESULTS, folder))
                  if f.startswith('runs_') and f.endswith('.csv')]
        if len(tagged) != 1:
            raise SystemExit(f'{folder}: no runs.csv and {len(tagged)} runs_<TAG>.csv files')
        path = os.path.join(RESULTS, folder, tagged[0])
    with open(path, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['method'] != method or int(r['N']) != N:
                continue
            has_model = r['spars'] != ''
            out[(r['dataset'], r['seed'])] = (
                r['fit'] == '1', int(round(float(r['spars']))) if has_model else None,
                float(r['oos_acc']) if r['oos_acc'] not in ('', None) else None)
    return out


def fit_kind(fx, fy):
    return 'both' if fx and fy else 'none' if not fx and not fy else 'y_only' if fy else 'x_only'


def mark(shape, kind, ms=7):
    """Marker style: fill by which model fits; red where the y method (MILP4) does not fit."""
    c = RED if kind in ('x_only', 'none') else MARK
    fill = {'both': dict(mfc=c), 'none': dict(mfc='white'),
            'y_only': dict(mfc=c, fillstyle='top', markerfacecoloralt='white'),
            'x_only': dict(mfc=c, fillstyle='right', markerfacecoloralt='white')}[kind]
    return dict(marker=shape, ms=ms, mew=1.1, color=c, ls='none', **fill)


def compare_spars(rx, ry):
    """'x', 'y' or 'tie': a fitting model beats one that doesn't; then fewer nonzeros."""
    (fx, sx, _), (fy, sy, _) = rx, ry
    if fx != fy:
        return 'x' if fx else 'y'
    if not fx:
        return 'tie'
    return 'tie' if sx == sy else 'x' if sx < sy else 'y'


ACC_TOL = 1e-6


def compare_acc(rx, ry):
    """'x', 'y' or 'tie': higher accuracy; a model beats no model.
    Tolerance ACC_TOL: GD stores accuracies in float32 and the MIP in float64, so the same
    number of correct points can differ by ~1e-9; two different counts differ by at least
    1 / (number of out-of-sample rows) >= 1 / 19020 > 5e-5."""
    ax_, ay = rx[2], ry[2]
    if ax_ is None and ay is None:
        return 'tie'
    if ay is None or (ax_ is not None and ax_ > ay + ACC_TOL):
        return 'x'
    if ax_ is None or ay > ax_ + ACC_TOL:
        return 'y'
    return 'tie'


def category(compare, rx, ry):
    """Summary category: 'only' when only the x method fits, else compare(rx, ry)."""
    return 'only' if rx[0] and not ry[0] else compare(rx, ry)


# marks counted in each category ("top" / "middle" / "bottom" = above / on / below the diagonal;
# "red" = a red mark, where MILP4 does not fit). Instances where only GD fits are a category of
# their own ('only'), shown with a red bar.
MARKS_SPARS = {'y': 'bottom ●, ◓', 'x': 'top ●', 'tie': 'middle ●, red ○', 'only': 'red ◑'}
MARKS_ACC = {'y': 'top ◆, top ⬘', 'x': 'bottom ◆, bottom ⬘, red ◇', 'tie': 'middle ◆, middle ⬘',
             'only': 'red ⬗'}


def summary(ax, res, lx, ly, marks):
    c = Counter(res)
    names = {'y': f'{ly} better', 'x': f'{lx} better', 'tie': 'tie', 'only': f'only {lx} fits'}
    # tie second, so that the x method's two lines are together
    for i, key in enumerate(('y', 'tie', 'x', 'only')):
        y = -0.2 - 0.075 * i
        ax.text(BAR_X0 - 0.02, y, cap(f'{names[key]} ({marks[key]})'), transform=ax.transAxes,
                ha='right', va='center', fontsize=9, color=INK)
        w = BAR_LEN * c[key] / BAR_FULL
        ax.add_patch(Rectangle((BAR_X0, y - 0.022), w, 0.044, transform=ax.transAxes,
                               facecolor=RED if key == 'only' else MARK, edgecolor='none',
                               clip_on=False))
        ax.text(BAR_X0 + w + 0.015, y, str(c[key]), transform=ax.transAxes, ha='left',
                va='center', fontsize=9, color=INK)
    return c


def draw_pairs(ax, pts, shape, none_y):
    """pts: list of (x, y, kind); one mark per distinct triple, count beside it. Off the "None"
    row: away from the diagonal (upper left above it, lower right otherwise). On the "None" row
    (y == none_y), where marks sit side by side: alternately above and below, in order of x."""
    counts = Counter(pts)
    for (x, y, kind), k in counts.items():
        ax.plot(x, y, zorder=3, **mark(shape, kind, ms=6.5))
    row = sorted((x, kind) for (x, y, kind), k in counts.items() if y == none_y and k > 1)
    alt = {item: i % 2 for i, item in enumerate(row)}
    for (x, y, kind), k in counts.items():
        if k <= 1:
            continue
        if y == none_y:
            above = alt[(x, kind)] == 0
            ax.annotate(str(k), (x, y), xytext=(0, 6 if above else -6), textcoords='offset points',
                        ha='center', va='bottom' if above else 'top', fontsize=7, color=INK, zorder=4)
        else:
            up = y > x
            ax.annotate(str(k), (x, y), xytext=(-4, 4) if up else (4, -4), textcoords='offset points',
                        ha='right' if up else 'left', va='bottom' if up else 'top', fontsize=7,
                        color=INK, zorder=4)


def set_ticks(ax, ticks, names, none_at, x_has_none):
    """Same ticks on both axes, except the x axis drops "None" when no x value is missing."""
    ax.set_yticks(ticks)
    ax.set_yticklabels(names)
    xt = [(t, n) for t, n in zip(ticks, names) if x_has_none or t != none_at]
    ax.set_xticks([t for t, _ in xt])
    ax.set_xticklabels([n for _, n in xt])


def plot_spars(ax, dx, dy, lx, ly):
    vals = [r[1] for d in (dx, dy) for r in d.values() if r[1] is not None]
    vmax = max(vals)
    none_at = vmax * SPARS_NONE_FACTOR
    pts = [(none_at if dx[s][1] is None else dx[s][1], none_at if dy[s][1] is None else dy[s][1],
            fit_kind(dx[s][0], dy[s][0])) for s in dx]
    draw_pairs(ax, pts, 'o', none_at)
    x_has_none = any(r[1] is None for r in dx.values())
    ax.set_xscale('log')
    ax.set_yscale('log')
    lo = min(vals) / 1.35
    ax.set_xlim(lo, none_at * 1.35)
    ax.set_ylim(lo, none_at * 1.35)
    ax.plot([lo, vmax], [lo, vmax], color=INK2, lw=0.8, zorder=1)
    edge = math.sqrt(vmax * none_at)
    if x_has_none:
        ax.axvline(edge, color=INK2, lw=0.8, ls='--', zorder=1)
    ax.axhline(edge, color=INK2, lw=0.8, ls='--', zorder=1)
    ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if lo <= t <= vmax] + [none_at]
    names = [str(t) for t in ticks[:-1]] + ['None']
    set_ticks(ax, ticks, names, none_at, x_has_none)
    ax.minorticks_off()
    ax.set_xlabel(cap(f'{lx} nonzeros'))
    ax.set_ylabel(cap(f'{ly} nonzeros'))
    return summary(ax, [category(compare_spars, dx[s], dy[s]) for s in dx], lx, ly, MARKS_SPARS)


def plot_acc(ax, dx, dy, lx, ly):
    vals = [r[2] for d in (dx, dy) for r in d.values() if r[2] is not None]
    lo = math.floor(min(vals) * 10) / 10        # axis start, a multiple of 0.1
    none_at = lo - ACC_NONE_GAP
    pts = [(none_at if dx[s][2] is None else dx[s][2], none_at if dy[s][2] is None else dy[s][2],
            fit_kind(dx[s][0], dy[s][0])) for s in dx]
    draw_pairs(ax, pts, 'D', none_at)
    x_has_none = any(r[2] is None for r in dx.values())
    ax.set_xlim(none_at - 0.05, 1.02)
    ax.set_ylim(none_at - 0.05, 1.02)
    ax.plot([lo, 1], [lo, 1], color=INK2, lw=0.8, zorder=1)
    edge = lo - ACC_NONE_GAP / 2
    if x_has_none:
        ax.axvline(edge, color=INK2, lw=0.8, ls='--', zorder=1)
    ax.axhline(edge, color=INK2, lw=0.8, ls='--', zorder=1)
    ticks = [none_at] + [round(lo + 0.1 * i, 1) for i in range(int(round((1 - lo) / 0.1)) + 1)]
    names = ['None'] + [f'{t:.1f}' for t in ticks[1:]]
    set_ticks(ax, ticks, names, none_at, x_has_none)
    ax.set_xlabel(cap(f'{lx} out-of-sample accuracy'))
    ax.set_ylabel(cap(f'{ly} out-of-sample accuracy'))
    return summary(ax, [category(compare_acc, dx[s], dy[s]) for s in dx], lx, ly, MARKS_ACC)


def make_figure(spec, ly, out_dir):
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                         'xtick.color': INK2, 'ytick.color': INK2})
    cases = spec['cases']
    fig, axes = plt.subplots(2, len(cases), figsize=(4.6 * len(cases), 13.2))
    for col, (N, K, xm, lx, xfolder) in enumerate(cases):
        dx = load(N, xfolder, xm)
        dy = load(N, MILP4[(N, K)], Y_METHOD)
        if set(dx) != set(dy):
            raise SystemExit(f'N={N} K={K}: the two methods do not cover the same instances')
        if any(r[1] is None for r in dx.values()):
            raise SystemExit(f'N={N} K={K}: a {lx} run has no model')
        for ax in axes[:, col]:
            ax.set_aspect('equal', adjustable='box')
            ax.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
        s = plot_spars(axes[0, col], dx, dy, lx, ly)
        a = plot_acc(axes[1, col], dx, dy, lx, ly)
        title = f'N = {N}, K = {K} ({len(dx)} instances)'
        if len({c[3] for c in cases}) > 1:      # x method differs between columns: name it
            title += f'\n{ly} vs. {lx}'
        axes[0, col].set_title(title, color=INK, fontsize=11)
        fits = Counter(fit_kind(dx[k][0], dy[k][0]) for k in dx)
        print(f'  N={N} K={K} ({lx}): fits {dict(fits)}; sparsity: {ly} better {s["y"]}, tie '
              f'{s["tie"]}, {lx} better {s["x"]}, only {lx} fits {s["only"]}; accuracy: {ly} better '
              f'{a["y"]}, tie {a["tie"]}, {lx} better {a["x"]}, only {lx} fits {a["only"]}')

    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.17, top=0.9, wspace=0.3, hspace=0.8)
    leg = dict(loc='lower center', frameon=False, fontsize=9, labelcolor=INK, handletextpad=0.5,
               columnspacing=1.8, markerscale=1.3)
    kinds = ['none', 'y_only', 'x_only', 'both']
    lgx = spec['legend_x']
    names = [cap(n) for n in ('neither fits', f'only {ly} fits', f'only {lgx} fits', 'both fit')]
    fig.legend([Line2D([], [], **mark('o', k)) for k in kinds], names, ncol=4,
               bbox_to_anchor=(0.5, axes[0, 0].get_position().y1 + 0.045),
               title=f'Sparsity: nonzero weights and biases (fewer is better; "None" = no {ly} '
                     f'model; number = instances with that pair of values)', title_fontsize=10,
               **leg)
    fig.legend([Line2D([], [], **mark('D', k)) for k in kinds], names, ncol=4,
               bbox_to_anchor=(0.5, axes[1, 0].get_position().y1 + 0.012),
               title=f'Out-of-sample accuracy (more is better; "None" = no {ly} model; number = '
                     f'instances with that pair of values)', title_fontsize=10, **leg)

    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, spec['out'])
    tight = dict(bbox_inches='tight', pad_inches=0.04) if TIGHT else {}
    fig.savefig(stem + '.png', dpi=200, **tight)
    fig.savefig(stem + '.eps', **tight)
    plt.close(fig)
    print(f'  saved {stem}.png / .eps')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--figure', choices=list(FIGURES) + ['all'], default='all')
    ap.add_argument('--label', action='append', default=[], metavar=f'{Y_METHOD}=NAME',
                    help=f'rename {Y_METHOD} in the plots (the GD names are set in FIGURES)')
    ap.add_argument('--out_dir', default=os.path.join(RESULTS, 'scatter_plots'))
    args = ap.parse_args()
    ly = Y_LABEL
    for kv in args.label:
        k, _, v = kv.partition('=')
        if k != Y_METHOD:
            ap.error(f'--label {kv}: only {Y_METHOD} can be renamed here')
        ly = v
    for name in (FIGURES if args.figure == 'all' else [args.figure]):
        print(f'figure {name}:')
        make_figure(FIGURES[name], ly, args.out_dir)


if __name__ == '__main__':
    main()
