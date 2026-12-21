"""Scatter-plot helpers for Figs. 3 and 4 (make_figures.py): one plot per (N, K) block, a method
x on the horizontal axis against a method y on the vertical axis, one mark per distinct pair of
values. Each row reads, top to bottom: column titles, summary bars (how often x is better, tie,
y is better), the plots with their x-axis titles, a boxed legend and a note under it.

Fig. 3, MILP (x) vs. eMILP (y), two rows:
  Runtimes, log scale. A mark's color says which method is better, its shape what happened:
    x                  both proven optimal within the time limit
    o, filled          one times out (drawn at the limit), both have a solution
    o, top half        one times out; only x has a solution
    o, bottom half     one times out; only y has a solution
    Both time out: counted in six squares beyond the time limit, each with its count beside it:
      bottom left       empty square                    neither has a solution
      top left          square, upper triangle filled   only x has a solution
      bottom right      square, lower triangle filled   only y has a solution
      top right         filled square                   both have solutions of the same value
      above top left    filled square, white arrow <-   both have a solution, x's is better
      right of b. right filled square, white arrow v    both have a solution, y's is better
    better = proven optimal faster, the only one proven optimal, or, when both time out, the
    only one with a solution or the better solution; tie = the same CPU time with both optimal,
    or both time out with no solution or solutions of the same value.
  Nonzeros (the objective), log scale; no solution is drawn at "None", beyond the largest value.
    Diamonds: filled = both have a solution, right half = only y, top half = only x, empty =
    neither. better = the lower objective or the only one with a solution.

Fig. 4, plain GD (x) vs. eMILP (y): out-of-sample accuracy, linear scale; no eMILP network
(eMILP does not fit its sample) is drawn at "None", below the lowest value, in red. Diamonds
filled by which network fits its training sample. better = higher accuracy, or a network
against none.
"""
import csv
import json
import math
import os
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.legend_handler import HandlerBase  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')

# ── settings (make_figures.py sets the ones marked *) ────────────────────────
X_METHOD, Y_METHOD = 'MILP1', 'MILP6'   # * method keys in the runs tables
TIME_LIMIT = 900.0
TIME_TIE = 0.0              # CPU times this close (s) count as a tie (timer step: 1/64 s)
T_MIN = 0.03                # CPU times below this are drawn at it (log axis)
# the both-time-out squares: a 2 x 2 grid at SQ_CENTER * SQ_STEP^(+-1) on each axis, plus one
# above the top-left square and one right of the bottom-right square, at SQ_CENTER * SQ_STEP^3;
# half-width a factor SQ_HALF (log space). All lie beyond the time limit on both axes
# (designed for a 300 s limit, scaled to TIME_LIMIT)
SQ_CENTER, SQ_STEP, SQ_HALF = 850.0 * 1.9 * TIME_LIMIT / 300.0, 1.45, 1.2
T_MAX = 7000.0 * 2.6 * TIME_LIMIT / 300.0   # time axis end, room for the squares and their counts
UB_NONE_FACTOR = 2.0        # nonzeros (log): "None" drawn at this factor x the largest value
EXTEND = 1 / 3              # share kept of how far the axes run past their last value
BORDER_INCHES = 0.04        # white border around the saved figure
PNG_DPI = 200
TIME_WORD = 'faster or better'
# reference layout (layout()): 4.6 in per column, 12.6 + 1.295 in high; plots PLOT_SCALE times
# larger, COL_GAP inches apart
PLOT_SCALE = 1.38
COL_GAP = 1.22              # *
LEGEND_BOX_LW = 0.8
FONT_SCALE = 1.0            # * every font size times this (fs())
SUMMARY_LINES = 3           # * summary lines per plot
SUMMARY_FONT = 10
SUMMARY_DY = 0.08           # summary line step, in axes fractions of the reference plot size
BAR_FULL = 115              # count drawn as a full-length bar (refit by fit_bars)
BAR_X0, BAR_LEN = 0.66, 0.24
# spaces of the layout, in points, between text boxes unless noted
TITLE_GAP = 8               # column titles -> first summary line
BAR_GAP = 0.07              # lowest summary line's center above the plot (axes fraction, as SUMMARY_DY)
LEGEND_GAP = 16             # x-axis titles (ink) -> legend box
ROW_GAP = 30.0217578125     # note (ink) -> next row's column titles (Fig. 3)

INK, INK2, GRID = '#191919', '#666666', '#e5e5e5'
MARK = '#257de0'
# a mark's color says which method is better (Okabe-Ito blue / vermillion and a neutral gray,
# checked for color-vision deficiencies)
UB_COLORS = {'y': '#0072b2', 'x': '#d55e00', 'tie': '#9a9a9a'}
TIME_COLORS = UB_COLORS
# Fig. 4: the samples eMILP does not fit, in a red used for nothing else; those marks all lie on
# the "None" row, where no other color can be, so position tells red from vermillion
GD_NOFIT = '#ec4647'
GD_COLORS = {**UB_COLORS, 'nofit': GD_NOFIT}
GD_FIT_KINDS = ['both', 'y_only', 'x_only', 'none']
# outcome of each both-time-out square: the better solution wins (compare_time)
SQUARE_OUTCOME = {'none': 'tie', 'both': 'tie', 'x_only': 'x', 'both_x': 'x', 'y_only': 'y',
                  'both_y': 'y'}
# legend marks, sized to look alike: circle, x and diamond marker sizes, and the squares'
# half-width as a fraction of the legend handle height
LEGEND_MS = {'o': 6.5, 'x': 6.0, 'D': 5.2}
LEGEND_SQ = 0.6


def fs(size):
    return size * FONT_SCALE


def cap(s):
    """First letter upper case, except when the first word is a name with its own
    capitalization, such as eMILP."""
    first = s.split(' ', 1)[0]
    if any(c.isupper() for c in first[1:]):
        return s
    return s[:1].upper() + s[1:]


def _tag(folder):
    """Run tag of a block folder CPAIOR/<TAG>/compare_<TAG>_N.._K..: its files end in _<TAG>."""
    return os.path.basename(os.path.dirname(folder))


# ── data ─────────────────────────────────────────────────────────────────────

def load_mip(N, folder, method):
    """{(dataset, seed): (optimal?, cpu seconds, objective or None)}"""
    out, tag = {}, _tag(folder)
    with open(os.path.join(RESULTS, folder, f'runs_{tag}.csv'), encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['method'] != method or int(r['N']) != N:
                continue
            obj = None
            if r['spars'] != '':
                with open(os.path.join(RESULTS, folder, 'runs',
                                       f"{r['dataset']}_N{N}_s{r['seed']}_{method}_{tag}.json")) as fj:
                    obj = int(round(float(json.load(fj)['objective'])))
            # optimal? comes from the status, never from cpu_seconds < TIME_LIMIT: a MILP6 run can
            # end early as TimeLimit (spare time is not given back to a subproblem stopped at its
            # own limit), and it is drawn at the limit like any other time-out. A run proven
            # infeasible within its bounds (NoSolution) is drawn as a time-out without a solution
            out[(r['dataset'], r['seed'])] = (r['status'] == 'Optimal', float(r['cpu_seconds']), obj)
    return out


def load_fit(N, folder, method):
    """{(dataset, seed): (fits?, nonzeros or None, out-of-sample accuracy or None)}"""
    out, tag = {}, _tag(folder)
    with open(os.path.join(RESULTS, folder, f'runs_{tag}.csv'), encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['method'] != method or int(r['N']) != N:
                continue
            has_model = r['spars'] != ''
            out[(r['dataset'], r['seed'])] = (
                r['fit'] == '1', int(round(float(r['spars']))) if has_model else None,
                float(r['oos_acc']) if r['oos_acc'] not in ('', None) else None)
    return out


def sol_kind(bx, by):
    """Which of the two has a solution: 'both', 'none', 'x_only' or 'y_only'."""
    if bx is not None and by is not None:
        return 'both'
    if bx is None and by is None:
        return 'none'
    return 'x_only' if bx is not None else 'y_only'


def compare_values(bx, by):
    """'x', 'y' or 'tie' for two objectives, None = no solution (lower is better)."""
    if bx is None and by is None:
        return 'tie'
    if by is None or (bx is not None and bx < by):
        return 'x'
    if bx is None or by < bx:
        return 'y'
    return 'tie'


def compare_time(rx, ry):
    """'x', 'y' or 'tie' for the runtime plots (see the module docstring)."""
    (ox, cx, bx), (oy, cy, by) = rx, ry
    if ox and oy:
        return 'tie' if abs(cx - cy) <= TIME_TIE else 'x' if cx < cy else 'y'
    if ox != oy:
        return 'x' if ox else 'y'
    return compare_values(bx, by)


def compare_acc(rx, ry):
    """'x', 'y' or 'tie': higher accuracy; a model beats no model."""
    ax_, ay = rx[2], ry[2]
    if ax_ is None and ay is None:
        return 'tie'
    if ay is None or (ax_ is not None and ax_ > ay + 1e-12):
        return 'x'
    if ax_ is None or ay > ax_ + 1e-12:
        return 'y'
    return 'tie'


def gd_category(rx, ry):
    """compare_acc, except 'nofit' when the y method (eMILP) does not fit."""
    return 'nofit' if not ry[0] else compare_acc(rx, ry)


def gd_fit_kind(fx, fy):
    return 'both' if fx and fy else 'none' if not fx and not fy else 'y_only' if fy else 'x_only'


# ── marks: circles, diamonds and squares, also used in the legends ───────────

def circle(kind, ms=7, c=None):
    c = c or MARK
    fill = {'both': dict(mfc=c), 'none': dict(mfc='white'),
            'x_only': dict(mfc=c, fillstyle='top', markerfacecoloralt='white'),
            'y_only': dict(mfc=c, fillstyle='bottom', markerfacecoloralt='white')}[kind]
    return dict(marker='o', ms=ms, mew=1.1, color=c, ls='none', **fill)


def diamond(kind, ms=7, c=None):
    """filled = both, right half = only the y method, top half = only the x method."""
    c = c or MARK
    fill = {'both': dict(mfc=c), 'none': dict(mfc='white'),
            'y_only': dict(mfc=c, fillstyle='right', markerfacecoloralt='white'),
            'x_only': dict(mfc=c, fillstyle='top', markerfacecoloralt='white')}[kind]
    return dict(marker='D', ms=ms, mew=1.1, color=c, ls='none', **fill)


# white arrow inside a filled square, in square units (-1..1), pointing left
ARROW_LEFT = [(-0.72, 0), (-0.08, 0.52), (-0.08, 0.2), (0.72, 0.2), (0.72, -0.2), (-0.08, -0.2),
              (-0.08, -0.52)]


def square_patches(cx, cy, half, kind, transform=None, lw=1.0, color=MARK):
    """Square centered at (cx, cy) with corners cx/half .. cx*half (log axes), or, with a
    transform, in that transform's units with half-width `half`. kind: 'none' (empty), 'x_only'
    (upper triangle filled), 'y_only' (lower triangle filled), 'both' (filled), 'both_x'
    (filled, white arrow left), 'both_y' (filled, white arrow down)."""
    if transform is None:       # log axes: unit u maps to cx * half**u
        def pt(u, v):
            return cx * half ** u, cy * half ** v
        kw = {}
    else:
        def pt(u, v):
            return cx + half * u, cy + half * v
        kw = dict(transform=transform)
    (x0, y0), (x1, y1) = pt(-1, -1), pt(1, 1)
    face = color if kind.startswith('both') else 'white'
    ps = [Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=face, edgecolor=color, lw=lw, **kw)]
    tri = {'x_only': [(x0, y0), (x0, y1), (x1, y1)],      # above the diagonal
           'y_only': [(x0, y0), (x1, y0), (x1, y1)]}      # below it
    if kind in tri:
        ps.append(Polygon(tri[kind], closed=True, facecolor=color, edgecolor=color, lw=lw, **kw))
    arrow = {'both_x': ARROW_LEFT, 'both_y': [(b, a) for a, b in ARROW_LEFT]}   # left / down
    if kind in arrow:
        ps.append(Polygon([pt(u, v) for u, v in arrow[kind]], closed=True, facecolor='white',
                          edgecolor='none', **kw))
    return ps


class SquareHandler(HandlerBase):
    def __init__(self, kind, color=MARK):
        super().__init__()
        self.kind, self.color = kind, color

    def create_artists(self, legend, orig, xd, yd, width, height, fontsize, trans):
        h = LEGEND_SQ * height
        return square_patches(xd + width / 2, yd + height / 2, h, self.kind, transform=trans,
                              color=self.color)


class QuestionSquareHandler(HandlerBase):
    """Legend mark: an empty square with a question mark inside ("both time out": the squares'
    own legend breaks those instances down)."""
    def __init__(self, color=INK):
        super().__init__()
        self.color = color

    def create_artists(self, legend, orig, xd, yd, width, height, fontsize, trans):
        h = LEGEND_SQ * height
        cx, cy = xd + width / 2, yd + height / 2
        q = Text(cx, cy, '?', ha='center', va='center_baseline', fontsize=0.85 * fontsize,
                 fontweight='bold', color=self.color, transform=trans)
        return square_patches(cx, cy, h, 'none', transform=trans, color=self.color) + [q]


# ── summary bars ─────────────────────────────────────────────────────────────

def summary(ax, res, labels, word='better', colors=None, extra=None):
    """Right-aligned lines above the plot, one per category (x better, tie, y better, then the
    keys of extra), each with a bar proportional to the count and the count, in the bar's color.
    word: the comparative in the captions. extra: {key: caption} of further categories."""
    c = Counter(res)
    names = {'x': f'{labels[X_METHOD]} is {word}', 'y': f'{labels[Y_METHOD]} is {word}', 'tie': 'Tie',
             **(extra or {})}
    txt = dict(fontsize=fs(SUMMARY_FONT), color=INK, va='center')
    ax.bar_rows = []        # (caption, bar, count text, count), for fit_bars
    for i, key in enumerate(('x', 'tie', 'y') + tuple(extra or ())):
        # the last line BAR_GAP above the plot; with PLOT_SCALE, the lines keep their distance
        # from the axis and from each other in inches
        y = 1 + (BAR_GAP + SUMMARY_DY * (SUMMARY_LINES - 1 - i)) / PLOT_SCALE
        anchor = (BAR_X0 - 0.02, y)
        caption = ax.text(*anchor, cap(names[key]), transform=ax.transAxes, ha='right', **txt)
        w = BAR_LEN * c[key] / BAR_FULL
        color = colors[key]
        bar = ax.add_patch(Rectangle((BAR_X0, y - 0.022 / PLOT_SCALE), w, 0.044 / PLOT_SCALE,
                                     transform=ax.transAxes, facecolor=color, edgecolor='none',
                                     clip_on=False))
        # bold makes up for a color lighter than the ink
        num = ax.text(BAR_X0 + w + 0.015, y, str(c[key]), transform=ax.transAxes, ha='left',
                      va='center', fontsize=fs(SUMMARY_FONT), color=color, fontweight='bold')
        ax.bar_rows.append((caption, bar, num, c[key]))
    return c


def fit_bars(fig, axes):
    """One bar scale for every summary, the largest that keeps each line inside its plot's
    horizontal extent: captions (right-aligned, 0.02 before the bars) start at or right of the
    y axis, counts (0.015 after the bars) end at or left of the plot's right edge. The bars
    start where the widest caption of all plots just fits, so they line up in every plot.
    Measured in the drawn figure, in axes fractions (all plots have the same size)."""
    r = fig.canvas.get_renderer()
    rows = [(ax, row) for ax in axes.flat for row in getattr(ax, 'bar_rows', [])]
    frac = lambda ax, t: t.get_window_extent(r).width / ax.bbox.width
    x0 = 0.02 + max(frac(ax, cap_) for ax, (cap_, *_) in rows)
    length = min((1 - x0 - 0.015 - frac(ax, num)) * BAR_FULL / n
                 for ax, (_, _, num, n) in rows if n)
    for ax, (cap_, bar, num, n) in rows:
        y = num.get_position()[1]
        w = length * n / BAR_FULL
        cap_.set_position((x0 - 0.02, y))
        bar.set_x(x0)
        bar.set_width(w)
        num.set_position((x0 + w + 0.015, y))
    return x0, length


# ── Fig. 3, runtimes ─────────────────────────────────────────────────────────

def plot_time(ax, data_x, data_y, labels):
    both_tl = Counter()
    for s in data_x:
        ox, cx, bx = data_x[s]
        oy, cy, by = data_y[s]
        if not ox and not oy:
            kind = sol_kind(bx, by)
            if kind == 'both' and bx != by:
                kind = 'both_x' if bx < by else 'both_y'
            both_tl[kind] += 1
            continue
        x = max(cx, T_MIN) if ox else TIME_LIMIT
        y = max(cy, T_MIN) if oy else TIME_LIMIT
        col = TIME_COLORS[compare_time(data_x[s], data_y[s])]
        if ox and oy:
            ax.plot(x, y, marker='x', ms=6, mew=1.2, color=col, ls='none', zorder=3)
        else:
            ax.plot(x, y, zorder=3, **circle(sol_kind(bx, by), c=col))

    # the squares, beyond the limit; each count sits on the side of the method its square
    # favors (smaller is better on both axes): left of the squares favoring x, below the squares
    # favoring y; the two that favor neither ('none', 'both', on the diagonal) have their counts
    # on the diagonal too: below left of 'none', above right of 'both'
    c, d = SQ_CENTER, SQ_STEP
    spots = {'x_only': (c / d, c * d, 'left'), 'both': (c * d, c * d, 'above_right'),
             'none': (c / d, c / d, 'below_left'), 'y_only': (c * d, c / d, 'below'),
             'both_x': (c / d, c * d ** 3, 'left'), 'both_y': (c * d ** 3, c / d, 'below')}
    for kind, (sx, sy, side) in spots.items():
        for p in square_patches(sx, sy, SQ_HALF, kind, lw=1.2,
                                color=TIME_COLORS[SQUARE_OUTCOME[kind]]):
            ax.add_patch(p)
        label = str(both_tl[kind])
        if side in ('below_left', 'above_right'):
            # the count's ink centered on the diagonal through the square's corner
            ink = TextPath((0, 0), label, size=fs(10)).get_extents()
            s = 3 + 0.5 * max(ink.width, ink.height)
            sgn = -1 if side == 'below_left' else 1
            corner = (sx * SQ_HALF ** sgn, sy * SQ_HALF ** sgn)
            # placed by its baseline origin, so the ink (not the text box) is what is centered
            cx, cy = ink.x0 + ink.width / 2, ink.y0 + ink.height / 2
            ax.annotate(label, corner, xytext=(sgn * s - cx, sgn * s - cy),
                        textcoords='offset points', ha='left', va='baseline', fontsize=fs(10),
                        color=INK)
            continue
        at, off, ha, va = {'left': ((sx / SQ_HALF, sy), (-5, 0), 'right', 'center'),
                           'below': ((sx, sy / SQ_HALF), (0, -3), 'center', 'top')}[side]
        ax.annotate(label, at, xytext=off, textcoords='offset points',
                    ha=ha, va=va, fontsize=fs(10), color=INK)

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(T_MIN / 1.3, T_MAX)
    ax.set_ylim(T_MIN / 1.3, T_MAX)
    ax.plot([T_MIN / 1.3, TIME_LIMIT], [T_MIN / 1.3, TIME_LIMIT], color=INK2, lw=0.8, zorder=1)
    # the dashed time-limit lines run past 900 only EXTEND of the way to the axis end (log scale)
    end = TIME_LIMIT * (T_MAX / TIME_LIMIT) ** EXTEND
    ax.plot([TIME_LIMIT, TIME_LIMIT], [T_MIN / 1.3, end], color=INK2, lw=0.8, ls='--', zorder=1)
    ax.plot([T_MIN / 1.3, end], [TIME_LIMIT, TIME_LIMIT], color=INK2, lw=0.8, ls='--', zorder=1)
    ax.dash_x = TIME_LIMIT
    ticks = [0.1, 1, 10, 100, TIME_LIMIT]
    ax.grid_ticks = ticks       # axes and grid are cut short by end_axes
    names = ['0.1', '1', '10', '100', f'{TIME_LIMIT:g}']
    ax.set_xticks(ticks)
    ax.set_xticklabels(names)
    ax.set_yticks(ticks)
    ax.set_yticklabels(names)
    ax.minorticks_off()
    ax.set_xlabel(f'{labels[X_METHOD]} CPU time (s)')
    ax.set_ylabel(f'{labels[Y_METHOD]} CPU time (s)')
    return both_tl, summary(ax, [compare_time(data_x[s], data_y[s]) for s in data_x], labels,
                            word=TIME_WORD, colors=TIME_COLORS)


def end_axes(ax, ref):
    """Runtime plot ax: the axes and the grid end a little past the time limit, as if 900 were
    the largest value: the space beyond only holds the squares, so it gets no scale. "A little"
    is the stretch the nonzeros plot ref has past its last tick ("None"), as a fraction of the
    axis length, so both plots look alike."""
    r0, r1 = ref.get_xlim()
    frac = math.log(r1 / max(ref.get_xticks())) / math.log(r1 / r0)
    x0, x1 = ax.get_xlim()
    lo, hi = x0, TIME_LIMIT * (x1 / x0) ** frac
    ax.spines['left'].set_bounds(lo, hi)
    ax.spines['bottom'].set_bounds(lo, hi)
    ax.grid(False)
    for t in ax.grid_ticks:
        for xs, ys in (([t, t], [lo, hi]), ([lo, hi], [t, t])):
            ax.plot(xs, ys, color=GRID, lw=0.8, zorder=0.5, solid_capstyle='butt')


# ── Fig. 3, nonzeros ─────────────────────────────────────────────────────────

def plot_ub(ax, data_x, data_y, labels):
    vals = [v for d in (data_x, data_y) for (_, _, v) in d.values() if v is not None]
    vmax = max(vals)
    none_at = vmax * UB_NONE_FACTOR      # log scale: "None" a fixed factor beyond the largest
    pairs = Counter((data_x[s][2], data_y[s][2]) for s in data_x)
    for (bx, by), k in pairs.items():
        x = none_at if bx is None else bx
        y = none_at if by is None else by
        ax.plot(x, y, zorder=3, **diamond(sol_kind(bx, by), ms=6.5,
                                          c=UB_COLORS[compare_values(bx, by)]))
        if k > 1:
            # beside the diamond, on the side away from the diagonal, where marks are sparser
            up = y > x
            ax.annotate(str(k), (x, y), xytext=(-4, 4) if up else (4, -4), textcoords='offset points',
                        ha='right' if up else 'left', va='bottom' if up else 'top', fontsize=fs(7),
                        color=INK, zorder=4)
    ax.set_xscale('log')
    ax.set_yscale('log')
    lo = min(vals) / 1.35
    lim = (lo, none_at * 1.35 ** EXTEND)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.plot([lo, vmax], [lo, vmax], color=INK2, lw=0.8, zorder=1)
    edge = math.sqrt(vmax * none_at)     # halfway between the largest value and "None"
    ax.axvline(edge, color=INK2, lw=0.8, ls='--', zorder=1)
    ax.axhline(edge, color=INK2, lw=0.8, ls='--', zorder=1)
    ax.dash_x = edge
    ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200) if lo <= t <= vmax] + [none_at]
    names = [str(t) for t in ticks[:-1]] + ['None']
    ax.set_xticks(ticks)
    ax.set_xticklabels(names)
    ax.set_yticks(ticks)
    ax.set_yticklabels(names)
    ax.minorticks_off()
    ax.set_xlabel(f'{labels[X_METHOD]} objective (nonzeros)')
    ax.set_ylabel(f'{labels[Y_METHOD]} objective (nonzeros)')
    return summary(ax, [compare_values(data_x[s][2], data_y[s][2]) for s in data_x], labels,
                   colors=UB_COLORS)


# ── Fig. 4, accuracy ─────────────────────────────────────────────────────────

def plot_gd_acc(ax, dx, dy, labels):
    """Out-of-sample accuracy, linear scale, "None" (no network) below the lowest value; one
    mark per distinct (x, y, fit kind, outcome), with the number of instances beside it when
    above 1: away from the diagonal, or, on the "None" row, alternately above and below."""
    lx, ly = labels[X_METHOD], labels[Y_METHOD]
    vals = [r[2] for d in (dx, dy) for r in d.values() if r[2] is not None]
    lo = math.floor(min(vals) * 10) / 10            # axis start, a multiple of 0.1
    none_at = lo - 0.12
    pts = [(none_at if dx[s][2] is None else dx[s][2], none_at if dy[s][2] is None else dy[s][2],
            gd_fit_kind(dx[s][0], dy[s][0]), gd_category(dx[s], dy[s])) for s in dx]
    counts = Counter(pts)
    for (x, y, kind, out), k in counts.items():
        # the axes end just past 1.0: marks at 1.0 are drawn whole, not cut by the axes' edge
        ax.plot(x, y, zorder=3, clip_on=False, **diamond(kind, ms=6.5, c=GD_COLORS[out]))
    row = sorted((x, kind, out) for (x, y, kind, out), k in counts.items() if y == none_at and k > 1)
    alt = {item: i % 2 for i, item in enumerate(row)}
    for (x, y, kind, out), k in counts.items():
        if k <= 1:
            continue
        if y == none_at:
            above = alt[(x, kind, out)] == 0
            ax.annotate(str(k), (x, y), xytext=(0, 6 if above else -6), textcoords='offset points',
                        ha='center', va='bottom' if above else 'top', fontsize=fs(7), color=INK,
                        zorder=4)
        else:
            up = y > x
            ax.annotate(str(k), (x, y), xytext=(-4, 4) if up else (4, -4),
                        textcoords='offset points', ha='right' if up else 'left',
                        va='bottom' if up else 'top', fontsize=fs(7), color=INK, zorder=4)
    x_has_none = any(r[2] is None for r in dx.values())
    ax.set_xlim(none_at - 0.05, 1 + 0.02 * EXTEND)
    ax.set_ylim(none_at - 0.05, 1 + 0.02 * EXTEND)
    ax.plot([lo, 1], [lo, 1], color=INK2, lw=0.8, zorder=1)
    edge = lo - 0.06
    if x_has_none:
        ax.axvline(edge, color=INK2, lw=0.8, ls='--', zorder=1)
    ax.axhline(edge, color=INK2, lw=0.8, ls='--', zorder=1)
    ticks = [none_at] + [round(lo + 0.1 * i, 1) for i in range(int(round((1 - lo) / 0.1)) + 1)]
    names = ['None'] + [f'{t:.1f}' for t in ticks[1:]]
    # same ticks on both axes; the x axis drops "None" when no x value is missing
    ax.set_yticks(ticks)
    ax.set_yticklabels(names)
    xt = [(t, n) for t, n in zip(ticks, names) if x_has_none or t != none_at]
    ax.set_xticks([t for t, _ in xt])
    ax.set_xticklabels([n for _, n in xt])
    ax.set_xlabel(cap(f'{lx} out-of-sample accuracy'))
    ax.set_ylabel(cap(f'{ly} out-of-sample accuracy'))
    return summary(ax, [gd_category(dx[s], dy[s]) for s in dx], labels,
                   word='more accurate', colors=GD_COLORS, extra={'nofit': f'{ly} does not fit'})


# ── layout ───────────────────────────────────────────────────────────────────

def legend_ink(fig, legends):
    """Ink extent (x0, x1, y0, y1, display pixels) of some legends or texts, found in the drawn
    figure's pixels inside their extents. The figure must have been drawn at the resolution it
    is saved."""
    r = fig.canvas.get_renderer()
    bb = Bbox.union([lg.get_window_extent(r) for lg in legends])
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].min(axis=2)
    Hpx = img.shape[0]
    r0, r1 = max(int(Hpx - bb.y1) - 2, 0), int(Hpx - bb.y0) + 3
    c0, c1 = max(int(bb.x0) - 2, 0), int(bb.x1) + 3
    ink = img[r0:r1, c0:c1] < 245
    rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    return (c0 + cols[0], c0 + cols[-1] + 1, Hpx - (r0 + rows[-1] + 1), Hpx - (r0 + rows[0]))


def legend_box(fig, legends, inner=None, pad=None, nest=1):
    """A thin rectangle around a row's legends, `pad` display pixels from their ink on every
    side. inner: legends (among `legends`) that get a box of their own inside, with the same
    padding; the outer box keeps `nest` paddings of clear space around the inner box."""
    lw = LEGEND_BOX_LW * fig.dpi / 72.0
    W, H = fig.bbox.width, fig.bbox.height

    def draw(x0, x1, y0, y1):
        fig.add_artist(Rectangle((x0 / W, y0 / H), (x1 - x0) / W, (y1 - y0) / H,
                                 transform=fig.transFigure, facecolor='none', edgecolor=INK2,
                                 lw=LEGEND_BOX_LW))

    x0, x1, y0, y1 = legend_ink(fig, legends)
    if inner:
        i0, i1, j0, j1 = legend_ink(fig, inner)
        i0, i1, j0, j1 = i0 - pad, i1 + pad, j0 - pad, j1 + pad
        draw(i0, i1, j0, j1)
        # the inner box's line counts as ink of the outer group
        extra = lw / 2 + (nest - 1) * pad
        x0, x1 = min(x0, i0 - extra), max(x1, i1 + extra)
        y0, y1 = min(y0, j0 - extra), max(y1, j1 + extra)
    draw(x0 - pad, x1 + pad, y0 - pad, y1 + pad)
    return y1 + pad + lw / 2              # top of the outer box's line (display pixels)


def layout(ncols):
    """Figure width and the plots' horizontal placement (left, right, wspace as figure
    fractions), from a reference layout of 4.6 in per column and 13.895 in high whose plots are
    square and limited by their height: the plots PLOT_SCALE times larger, COL_GAP inches apart,
    margins to the plots as in the reference."""
    W0 = 4.6 * ncols
    H0 = 12.6 + 1.295
    adj = dict(left=0.1, right=0.97, bottom=0.12, top=0.815 - 0.035, wspace=0.35,
               hspace=1.0 + 0.307)
    bw0 = W0 * (adj['right'] - adj['left']) / (ncols + adj['wspace'] * (ncols - 1))
    bh0 = H0 * (adj['top'] - adj['bottom']) / (2 + adj['hspace'])
    side0 = min(bw0, bh0)
    side = side0 * PLOT_SCALE
    lm = adj['left'] * W0 + (bw0 - side0) / 2
    rm = (1 - adj['right']) * W0 + (bw0 - side0) / 2
    W = lm + ncols * side + (ncols - 1) * COL_GAP + rm
    return W, dict(left=lm / W, right=1 - rm / W, wspace=COL_GAP / side)


def new_figure(ncols, nrows, H):
    """A tall canvas H inches high (cropped when saved), drawn at the PNG's resolution, with
    nrows x ncols square plots placed horizontally (their height is set by stack_row)."""
    plt.rcParams.update({'font.size': fs(10), 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                         'xtick.color': INK2, 'ytick.color': INK2})
    W, a = layout(ncols)
    side = (a['right'] - a['left']) * W / (ncols + a['wspace'] * (ncols - 1))   # inches
    fig = plt.figure(figsize=(W, H), dpi=PNG_DPI)
    x0s = [a['left'] * W + c * side * (1 + a['wspace']) for c in range(ncols)]
    axes = np.array([[fig.add_axes([x / W, 0.5, side / W, side / H]) for x in x0s]
                     for _ in range(nrows)])
    for ax in axes.flat:
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sd in ('top', 'right'):
            ax.spines[sd].set_visible(False)
    return fig, axes, side


def stack_row(fig, axes_row, blocks, inner, note, gap, cur, side_px, prefix, row_gap=ROW_GAP):
    """One row, from the top (cur, display pixels) down: the column titles (ax.case_title,
    centered at ax.title_x, after `prefix`), the summary bars and plots (axes_row moved into
    place), the legend blocks in a box (inner: blocks with a box of their own) and the note
    under it. gap: the legends' block spacing (the box padding is half of it); side_px: plot
    side. The bars sit above the highest ink inside the plots as they would above the plots'
    top edge (the runtime plots' axes run on above the squares, with nothing drawn there).
    Returns the next row's top: row_gap points below the note's ink."""
    r = fig.canvas.get_renderer()
    px, Hpx = PNG_DPI / 72.0, fig.bbox.height
    lw = LEGEND_BOX_LW * px
    texts = [fig.text(ax.transAxes.transform((ax.title_x, 0))[0] / fig.bbox.width, cur / Hpx,
                      prefix + ax.case_title, ha='center', va='top', fontsize=fs(11),
                      fontweight='bold', color=INK) for ax in axes_row]
    fig.canvas.draw()
    cur = min(t.get_window_extent(r).y0 for t in texts) - TITLE_GAP * px
    # plots: the first summary line's text box starts at cur
    line_h = max(n.get_window_extent(r).height for ax in axes_row for _, _, n, _ in ax.bar_rows)
    above = (BAR_GAP + SUMMARY_DY * (SUMMARY_LINES - 1)) / PLOT_SCALE * side_px
    top = cur - line_h / 2 - above
    for ax in axes_row:
        p = ax.get_position()
        ax.set_position([p.x0, (top - side_px) / Hpx, p.width, p.height])
    fig.canvas.draw()
    # the space from the lowest summary line to the plots' highest ink (scanned in the plots'
    # columns from that line down) is made what it would be to the top edge: the plots move up
    # by the difference, the bars down by it in axes fractions, so nothing above them moves
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].min(axis=2)
    low = min(min(t.get_window_extent(r).y0 for t in (cap_, num))
              for ax in axes_row for cap_, _, num, _ in ax.bar_rows[-1:])
    band = []
    for ax in axes_row:
        bb = ax.bbox
        r0, r1 = int(round(Hpx - low)) + 1, int(round(Hpx - bb.y0))
        rows = np.flatnonzero((img[r0:r1, int(bb.x0):int(bb.x1)] < 245).any(axis=1))
        ink_top = Hpx - (r0 + rows[0]) if len(rows) else bb.y1
        band.append(bb.y1 - ink_top)
    g = min(band)
    for ax in axes_row:
        p = ax.get_position()
        ax.set_position([p.x0, p.y0 + g / Hpx, p.width, p.height])
        for cap_, bar, num, _ in ax.bar_rows:
            for t in (cap_, num):
                x, y = t.get_position()
                t.set_position((x, y - g / side_px))
            bar.set_y(bar.get_y() - g / side_px)
    fig.canvas.draw()
    # legend box under the x-axis titles
    cur = legend_ink(fig, [ax.xaxis.label for ax in axes_row])[2] - LEGEND_GAP * px
    dy = cur - (legend_ink(fig, blocks)[3] + gap / 2 + lw / 2)
    for lg in blocks:
        b = lg.get_bbox_to_anchor()
        lg.set_bbox_to_anchor((0.5, (b.y0 + dy) / Hpx), transform=fig.transFigure)
    fig.canvas.draw()
    legend_box(fig, blocks, inner=inner, pad=gap / 2, nest=1)
    bottom = legend_ink(fig, blocks)[2] - gap / 2 - lw / 2
    # the note, its ink as far below the box as the box's padding
    t = fig.text(0.5, bottom / Hpx, note, ha='center', va='top', fontsize=fs(10), color=INK)
    fig.canvas.draw()
    ink_top = legend_ink(fig, [t])[3]
    t.set_position((0.5, (bottom - gap / 2 - (ink_top - bottom)) / Hpx))
    fig.canvas.draw()
    return legend_ink(fig, [t])[2] - row_gap * px


def stack_legends(fig, blocks, gap):
    """Legend blocks listed bottom to top: each is moved so that the ink of the one above
    starts `gap` display pixels above the ink of the one below (the lowest stays)."""
    Hpx = fig.bbox.height
    for i in range(1, len(blocks)):
        dy = legend_ink(fig, [blocks[i - 1]])[3] + gap - legend_ink(fig, [blocks[i]])[2]
        for lg in blocks[i:]:               # move the block and everything above it
            a = lg.get_bbox_to_anchor()
            # in fig.transFigure, like the original anchor: a bare tuple would be taken
            # relative to fig.bbox, which bbox_inches='tight' replaces when saving
            lg.set_bbox_to_anchor((0.5, (a.y0 + dy) / Hpx), transform=fig.transFigure)
        fig.canvas.draw()


def save(fig, stem, side_inches):
    """PNG and EPS cropped to the content, with side_inches of white space left and right."""
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    m = side_inches + BORDER_INCHES
    box = Bbox([[tb.x0 - m, tb.y0 - BORDER_INCHES], [tb.x1 + m, tb.y1 + BORDER_INCHES]])
    fig.savefig(stem + '.png', dpi=PNG_DPI, bbox_inches=box)
    fig.savefig(stem + '.eps', bbox_inches=box)
    plt.close(fig)
    print(f'saved {os.path.relpath(stem)}.png / .eps')


# ── the figures ──────────────────────────────────────────────────────────────

LEG = dict(loc='lower center', frameon=False, handletextpad=0.5, labelspacing=0.6,
           columnspacing=1.8, markerscale=1.3, labelcolor=INK)


def mip_legends(fig, lx, ly, circles_used, y_col, y_mid, fy):
    """The legends of both rows of Fig. 3 (figure legends, anchored by their lower center), each
    in two columns, filled column by column: runtimes, the three colors at y_col, the squares
    and the marks above them; nonzeros, the colors at y_mid and the diamonds above them.
    Returns the five legends (runtime colors, squares, marks, nonzeros colors, diamonds)."""
    leg = dict(LEG, fontsize=fs(9))
    outcomes = ('x', 'tie', 'y')
    time_colors = fig.legend(
        [Rectangle((0, 0), 1, 1, facecolor=TIME_COLORS[k], edgecolor='none') for k in outcomes],
        [cap(f'{lx} is {TIME_WORD}'), 'Tie', cap(f'{ly} is {TIME_WORD}')],
        ncol=3, bbox_to_anchor=(0.5, y_col), handlelength=1.2, handleheight=0.9, **leg)
    y_top = y_col + 0.024 * fy
    xo_mark = {'opt': Line2D([], [], marker='x', ms=LEGEND_MS['x'], mew=1.2, color=INK, ls='none'),
               **{k: Line2D([], [], **circle(k, ms=LEGEND_MS['o'], c=INK))
                  for k in ('x_only', 'y_only', 'both')},
               'tl': Rectangle((0, 0), 1, 1)}
    xo_text = {'opt': 'both find an optimal solution',
               'x_only': f'only {lx} finds a solution by timeout',
               'y_only': f'only {ly} finds a solution by timeout',
               'both': 'one times out; both find a solution',
               'tl': 'both time out (see breakdown below)'}
    # a circle kind that no plot uses gets no entry: left column only x (if used) over both
    # optimal over both time out, right column only y over both have a solution
    xo = ['x_only', 'opt', 'tl', 'y_only', 'both']
    xo = [k for k in xo if k in ('opt', 'tl') or k in circles_used]
    if 'x_only' not in xo:          # 2 x 2: row 1 = both optimal, both have a solution;
        xo = ['opt', 'y_only', 'both', 'tl']        # row 2 = only y, both time out
        xo = [k for k in xo if k in ('opt', 'tl') or k in circles_used]
    top_legend = fig.legend([xo_mark[k] for k in xo], [cap(xo_text[k]) for k in xo],
                            handler_map={xo_mark['tl']: QuestionSquareHandler(INK)}, ncol=2,
                            bbox_to_anchor=(0.5, y_top + 0.045 * fy), title_fontsize=10, **leg)
    sq_text = {'none': 'neither finds a solution', 'x_only': f'only {lx} finds a solution',
               'y_only': f'only {ly} finds a solution', 'both': 'both find solutions of the same value',
               'both_x': f"both find a solution; {lx}'s is better",
               'both_y': f"both find a solution; {ly}'s is better"}
    # row 1 = neither, only y, only x; row 2 = same value, y better, x better
    kinds_sq = ['none', 'both', 'y_only', 'both_y', 'x_only', 'both_x']
    sq = [Rectangle((0, 0), 1, 1) for _ in kinds_sq]
    sq_legend = fig.legend(
        sq, [cap(sq_text[k]) for k in kinds_sq],
        handler_map={h: SquareHandler(k, color=INK) for h, k in zip(sq, kinds_sq)},
        ncol=3, bbox_to_anchor=(0.5, y_top), **leg)
    ub_colors = fig.legend(
        [Rectangle((0, 0), 1, 1, facecolor=UB_COLORS[k], edgecolor='none') for k in outcomes],
        [cap(f'{lx} is better'), 'Tie', cap(f'{ly} is better')],
        ncol=3, bbox_to_anchor=(0.5, y_mid), handlelength=1.2, handleheight=0.9, **leg)
    d_text = {'none': 'neither finds a solution', 'x_only': f'only {lx} finds a solution',
              'y_only': f'only {ly} finds a solution', 'both': 'both find a solution'}
    # the grid mirrors where each case sits in the plot: left column x_only over both, right
    # column none over y_only
    kinds = ['x_only', 'both', 'none', 'y_only']
    bottom_legend = fig.legend(
        [Line2D([], [], **diamond(k, ms=LEGEND_MS['D'], c=INK)) for k in kinds],
        [cap(d_text[k]) for k in kinds], ncol=2, bbox_to_anchor=(0.5, y_mid + 0.024 * fy),
        title_fontsize=10, **leg)
    return time_colors, sq_legend, top_legend, ub_colors, bottom_legend


def make_mip_figure(cases, labels, stem, notes, prefixes, side_margin):
    """Fig. 3: MIP X_METHOD vs. Y_METHOD, runtimes (top row) and nonzeros (bottom row), one
    column per block. cases: (N, K, {method: folder}); labels: {method: name}; notes: one text
    under each row's legend box; prefixes: one text in front of each row's column titles;
    side_margin: white space left and right of the content, as a share of its width."""
    lx, ly = labels[X_METHOD], labels[Y_METHOD]
    H = 40.0
    fig, axes, side = new_figure(len(cases), 2, H)
    circles_used = set()        # circle kinds drawn in some plot (one method times out)
    for col, (N, K, folders) in enumerate(cases):
        dx = load_mip(N, folders[X_METHOD], X_METHOD)
        dy = load_mip(N, folders[Y_METHOD], Y_METHOD)
        if set(dx) != set(dy):
            raise SystemExit(f'N={N} K={K}: the two methods do not cover the same instances')
        circles_used |= {sol_kind(dx[s][2], dy[s][2]) for s in dx if dx[s][0] != dy[s][0]}
        squares, top = plot_time(axes[0, col], dx, dy, labels)
        bottom = plot_ub(axes[1, col], dx, dy, labels)
        end_axes(axes[0, col], axes[1, col])
        # column titles centered between the y axis and the dashed vertical line (time limit /
        # "None" edge), the region that holds the data
        for ax in axes[:, col]:
            mid = ax.transLimits.transform(ax.transScale.transform((ax.dash_x, 1)))[0] / 2
            ax.case_title, ax.title_x = f'N = {N}, K = {K} (n={len(dx)})', mid
        print(f'N={N} K={K}: time: {lx} better {top["x"]}, {ly} better {top["y"]}, tie {top["tie"]}; '
              f'objective: {lx} better {bottom["x"]}, {ly} better {bottom["y"]}, tie {bottom["tie"]}; '
              f'both time out {dict(squares)}')
    # legends anchored anywhere for now, clear of the plots, and moved below them by stack_row
    H0 = 12.6 + 1.295
    (time_colors, sq_legend, top_legend, ub_colors,
     bottom_legend) = mip_legends(fig, lx, ly, circles_used, 0.8, 0.25, H0 / H)
    fig.canvas.draw()
    fit_bars(fig, axes)
    # the space between the nonzeros row's two legend blocks (ink to ink) spaces the blocks of
    # both rows and pads the boxes by half of it
    gap = legend_ink(fig, [bottom_legend])[2] - legend_ink(fig, [ub_colors])[3]
    stack_legends(fig, [time_colors, sq_legend, top_legend], gap)
    cur = fig.bbox.height - 0.5 * PNG_DPI          # top of the next element (display pixels)
    rows = [([top_legend, sq_legend, time_colors], [sq_legend]), ([bottom_legend, ub_colors], None)]
    for row, ((blocks, inner), note, prefix) in enumerate(zip(rows, notes, prefixes)):
        cur = stack_row(fig, axes[row], blocks, inner, note, gap, cur, side * PNG_DPI, prefix)
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    save(fig, stem, side_margin * tb.width)


def make_gd_acc_figure(cases, ly, legend_x, stem, note, prefix, side_inches):
    """Fig. 4: GD (x) vs. a MIP formulation (y), out-of-sample accuracy, one column per block.
    cases: (N, K, GD key in its runs table, GD name in that column, GD folder, MIP key, MIP
    folder); legend_x: GD's name in the legends; side_inches: white space left and right."""
    global X_METHOD, Y_METHOD
    X_METHOD, Y_METHOD = 'GD', 'MIP'
    H = 20.0
    fig, axes, side = new_figure(len(cases), 1, H)
    axes = axes[0]
    kinds_used = set()
    for ax, (N, K, xm, lx, xfolder, ym, yfolder) in zip(axes, cases):
        dx, dy = load_fit(N, xfolder, xm), load_fit(N, yfolder, ym)
        if set(dx) != set(dy):
            raise SystemExit(f'N={N} K={K}: the two methods do not cover the same instances')
        kinds_used |= {gd_fit_kind(dx[s][0], dy[s][0]) for s in dx}
        res = plot_gd_acc(ax, dx, dy, {X_METHOD: lx, Y_METHOD: ly})
        ax.case_title, ax.title_x = f'N = {N}, K = {K} (n={len(dx)})', 0.5
        print(f'N={N} K={K} ({lx}): accuracy: {ly} more accurate {res["y"]}, tie '
              f'{res["tie"]}, {lx} more accurate {res["x"]}, {ly} does not fit {res["nofit"]}')
    leg = dict(LEG, fontsize=fs(9))
    fit_text = {'both': 'both fit the training sample',
                'y_only': f'only {ly} fits the training sample',
                'x_only': f'only {legend_x} fits the training sample',
                'none': 'neither fits the training sample'}
    kinds = [k for k in GD_FIT_KINDS if k in kinds_used]   # a kind no plot uses: no entry
    H0 = 12.6 + 1.295
    colors = fig.legend(
        [Rectangle((0, 0), 1, 1, facecolor=GD_COLORS[k], edgecolor='none')
         for k in ('x', 'tie', 'y', 'nofit')],
        [cap(f'{legend_x} is more accurate'), 'Tie', cap(f'{ly} is more accurate'),
         f'{ly} does not fit'],
        ncol=4, bbox_to_anchor=(0.5, 0.3), handlelength=1.2, handleheight=0.9, **leg)
    fills = fig.legend(
        [Line2D([], [], **diamond(k, ms=LEGEND_MS['D'], c=INK)) for k in kinds],
        [cap(fit_text[k]) for k in kinds], ncol=2 if len(kinds) > 2 else len(kinds),
        bbox_to_anchor=(0.5, 0.3 + 0.024 * H0 / H), **leg)
    fig.canvas.draw()
    fit_bars(fig, axes.reshape(1, -1))
    gap = legend_ink(fig, [fills])[2] - legend_ink(fig, [colors])[3]
    stack_row(fig, axes, [fills, colors], None, note, gap, fig.bbox.height - 0.5 * PNG_DPI,
              side * PNG_DPI, prefix)
    save(fig, stem, side_inches)
