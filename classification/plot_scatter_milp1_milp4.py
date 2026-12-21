"""Scatter plots of one MIP formulation (x) vs. another (y), one column per case (N = 10, K = 5;
N = 10, K = 10; N = 20, K = 5), each figure saved in PNG and EPS. Figures (FIGURES below;
--figure picks one, default all):
  MILP1_MILP4     MILP1 (x) vs. MILP4 (y), experiments 10 and 13    -> scatter_plots_MILP1_MILP4
  MILP1_MILP5b    MILP1 (x) vs. MILP5b (y), experiments 10 and 15   -> scatter_plots_MILP1_MILP5b
  MILP4_MILP5a    MILP4 (x) vs. MILP5a (y), experiments 13 and 14   -> scatter_plots_MILP4_MILP5a
  MILP4_MILP5b    MILP4 (x) vs. MILP5b (y), experiments 13 and 15   -> scatter_plots_MILP4_MILP5b
  MILP5a_MILP5b   MILP5a (x) vs. MILP5b (y), experiments 14 and 15  -> scatter_plots_MILP5a_MILP5b
The description below uses MILP1 / MILP4 for the x / y method.

Convention for half-filled marks: top half filled = better for MILP1 (the x method), bottom
half filled = better for MILP4 (the y method).

Top row, log scale: CPU time of each instance.
  x                  both proven optimal within the time limit
  o, filled          one times out (drawn at the limit) but has a solution, as does the other
  o, top half        one times out; only MILP1 has a solution
  o, bottom half     one times out; only MILP4 has a solution
  Both time out: counted in six squares beyond the time limit, each with its count beside it:
    bottom left       empty square                    neither has a solution
    top left          square, upper triangle filled   only MILP1 has a solution
    bottom right      square, lower triangle filled   only MILP4 has a solution
    top right         filled square                   both have solutions of the same value
    above top left    filled square, white arrow <-   both have a solution, MILP1's is better
    right of b. right filled square, white arrow v    both have a solution, MILP4's is better
  The triangles are split along the square's diagonal parallel to the plot's main diagonal.
  Below each plot: MILP1 better / MILP4 better / tie, where better = proven optimal faster,
  the only one proven optimal, the only one with a solution when both time out, or the better
  solution when both time out with one; tie = proven optimal in the same CPU time (within
  TIME_TIE), or both time out with no solution or with solutions of the same value.

Bottom row, log scale: objective (number of nonzeros, the UB) of the solution each found.
An instance without a solution is placed at a special coordinate beyond the largest objective,
labeled "None". Each distinct pair of values is one diamond (the style of the GD-vs-MIP figures,
plot_scatter_gd_milp4.py), with the number of instances beside it when above 1: filled = both
have a solution, right half = only MILP4 (y), top half = only MILP1 (x), empty = neither; all
in one color (no red). Below each plot: MILP1 better / MILP4 better / tie, where better = the
lower objective or the only one with a solution; tie = the same objective or no solution for
either.

Usage (from the repository root):
    python classification/plot_scatter_milp1_milp4.py
    python classification/plot_scatter_milp1_milp4.py --label MILP4="MILP (ours)" --out_dir some/folder
"""
import argparse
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
from matplotlib.transforms import Affine2D, Bbox, ScaledTranslation  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')

# ── customize here ────────────────────────────────────────────────────────────
# method key in runs.csv -> name shown in the plots (or use --label key=name)
LABELS = {'MILP1': 'MILP1', 'MILP4': 'MILP4', 'MILP5a': 'MILP5a', 'MILP5b': 'MILP5b',
          'MILP6': 'MILP6', 'MINLP1': 'MINLP1'}
# run folders per method and case; MILP4 = the reruns with the new cutoff (experiment 13),
# MILP5a = experiment 14, MILP5b = experiment 15
FOLDERS = {'MILP1': {(10, 5): 'compare_20261206_115540_formulations_K5',
                     (10, 10): 'compare_20261206_115540_formulations_K10',
                     (20, 5): 'compare_20261206_115540_formulations_K5'},
           'MILP4': {(10, 5): 'compare_20261207_153431_MILP4rerun_N10_K5',
                     (10, 10): 'compare_20261207_160214_MILP4rerun_N10_K10',
                     (20, 5): 'compare_20261207_164123_MILP4rerun_N20_K5'},
           **{f'MILP5{v}': {(N, K): f'compare_MILP5{v}_N{N}_K{K}'
                            for N, K in ((10, 5), (10, 10), (20, 5))} for v in 'ab'}}
# figures: name -> (x method, y method, output name); --figure picks one, default all (a figure
# whose runs do not exist yet is skipped)
FIGURES = {'MILP1_MILP4': ('MILP1', 'MILP4', 'scatter_plots_MILP1_MILP4'),
           'MILP1_MILP5b': ('MILP1', 'MILP5b', 'scatter_plots_MILP1_MILP5b'),
           'MILP4_MILP5a': ('MILP4', 'MILP5a', 'scatter_plots_MILP4_MILP5a'),
           'MILP4_MILP5b': ('MILP4', 'MILP5b', 'scatter_plots_MILP4_MILP5b'),
           'MILP5a_MILP5b': ('MILP5a', 'MILP5b', 'scatter_plots_MILP5a_MILP5b')}
CASE_LIST = [(10, 5), (10, 10), (20, 5)]
# set per figure by main(): the x and y methods, (N, K, {method: folder}) per column, output
X_METHOD, Y_METHOD = 'MILP1', 'MILP4'
CASES = [(N, K, {m: FOLDERS[m][(N, K)] for m in (X_METHOD, Y_METHOD)}) for N, K in CASE_LIST]
OUT_NAME = 'scatter_plots_MILP1_MILP4'
TIME_LIMIT = 300.0
TIME_TIE = 0.0                      # CPU times this close (s) count as a tie (timer step: 1/64 s)
T_MIN = 0.03                        # CPU times below this are drawn at it (log axis)
# the both-time-out squares: a 2 x 2 grid at SQ_CENTER * SQ_STEP^(+-1) on each axis, plus one
# above the top-left square and one right of the bottom-right square, at SQ_CENTER * SQ_STEP^3
# (so all neighbors are the same distance apart); half-width a factor
# SQ_HALF (log space). All lie beyond the time limit on both axes, where no other mark can be
# (a timed-out run is drawn exactly at the limit)
# SQ_CENTER and T_MAX are for a 300 s limit and scale with TIME_LIMIT (sq_center(), t_max())
SQ_CENTER, SQ_STEP, SQ_HALF = 850.0, 1.45, 1.2
T_MAX = 7000.0                      # axis end, room for the squares and their counts
# run tag (run_compare.py --tag): read runs_<TAG>.csv and *_<TAG>.json; '' for untagged runs.
# FOLDER_TAGS: {folder: tag} for folders of another run (e.g. eMILP from SATURDAY next to MILP
# from THURSDAY); other folders use TAG
TAG = ''
FOLDER_TAGS = {}
# optional bold heading at the top of the figure (None: none). With it, the top legend's title
# becomes a separate line "Metric: CPU time ..." just under the heading, with a gap before the
# legend entries
TITLE_PAD = 16              # points between a column title (N, K, n) and the plot under it
TOP_TITLE = None
TOP_TITLE_FONT = 15
# a word of each heading (None: none) drawn in HIGHLIGHT_TEXT on a HIGHLIGHT_COLOR rectangle
# that reaches halfway to the neighboring words, with the same margin above and below
TOP_TITLE_HIGHLIGHT = None
BOTTOM_TITLE_HIGHLIGHT = None
HIGHLIGHT_COLOR = 'black'
HIGHLIGHT_TEXT = 'white'
TOP_TITLE_GAP = 4           # points between the metric line and the heading
TOP_METRIC_GAP = 9          # points between the legend entries and the metric line
TOP_TITLE_ROOM = 0.035      # the plots start this much lower (figure fraction) to make room
# the same for the bottom row (None: none); with it, the bottom row also gets the column titles
# and its legend title becomes "Metric: Solution value (...)"
BOTTOM_TITLE = None
BOTTOM_TITLE_HSPACE = 0.307 # extra space between the rows for it (fraction of a plot's height)
BOTTOM_TITLE_INCHES = 1.295 # and the figure is this much taller
BORDER_INCHES = 0.04        # white border around the saved figure (tight bounding box)
PNG_DPI = 200
# comparative for the CPU-time row ("MILP is faster or better"): an instance where a method times
# out is decided by the solution values, so "faster" alone does not cover what is counted
TIME_WORD = 'faster or better'
# plots this many times larger than in the reference layout, in width and height; gaps keep
# their size (see layout()). COL_GAP: inches between the columns' plots (None: reference)
PLOT_SCALE = 1.0
COL_GAP = None
HEADROOM = 1.0          # inches of blank canvas above the top heading (cropped when saved)
# thin rectangle around each row's legends (False: none), LEGEND_BOX_PAD points outside the
# legend entries, in the axes' edge color
LEGEND_BOX = False
LEGEND_BOX_PAD = 4
LEGEND_BOX_LW = 0.8
LEGEND_BOX_NEST = 2     # clear space between a nested box and its outer box, in LEGEND_BOX_PADs


def _sfx(folder=None):
    tag = FOLDER_TAGS.get(folder, TAG)
    return f'_{tag}' if tag else ''


def sq_center():
    return SQ_CENTER * TIME_LIMIT / 300.0


def t_max():
    return T_MAX * TIME_LIMIT / 300.0
UB_NONE_FACTOR = 2.0                # bottom row (log): "None" drawn at this factor x the largest UB
MARK = '#257de0'                    # default mark color (marks without an outcome color)
# both rows: a mark's color says which method is better (faster in the top row), its shape and
# fill what happened (Okabe-Ito blue / vermillion and a neutral gray, checked for color-vision
# deficiencies, 2026-12-12); no red, which the GD-vs-MIP figures use for models that do not fit
UB_COLORS = {'y': '#0072b2', 'x': '#d55e00', 'tie': '#9a9a9a'}
TIME_COLORS = UB_COLORS
# outcome of each both-time-out square (top row): the better solution wins (compare_time)
SQUARE_OUTCOME = {'none': 'tie', 'both': 'tie', 'x_only': 'x', 'both_x': 'x', 'y_only': 'y',
                  'both_y': 'y'}
INK, INK2, GRID = '#191919', '#666666', '#e5e5e5'


def load(N, folder, method):
    """{(dataset, seed): (optimal?, cpu seconds, objective or None)}"""
    out = {}
    with open(os.path.join(RESULTS, folder, f'runs{_sfx(folder)}.csv'), encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['method'] != method or int(r['N']) != N:
                continue
            obj = None
            if r['spars'] != '':
                with open(os.path.join(RESULTS, folder, 'runs',
                                       f"{r['dataset']}_N{N}_s{r['seed']}_{method}{_sfx(folder)}.json")) as fj:
                    obj = int(round(float(json.load(fj)['objective'])))
            # optimal? comes from the status, never from cpu_seconds < TIME_LIMIT: a MILP6 run can
            # end early as TimeLimit (spare time is not given back to a subproblem that was stopped
            # at its own limit), and it must be drawn at the limit like any other time-out. A run
            # proven infeasible within its bounds (status NoSolution, no retries) is not optimal
            # and has no solution: drawn as a time-out without a solution
            out[(r['dataset'], r['seed'])] = (r['status'] == 'Optimal', float(r['cpu_seconds']), obj)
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
    """'x', 'y' or 'tie' for the top row (see the module docstring)."""
    (ox, cx, bx), (oy, cy, by) = rx, ry
    if ox and oy:
        return 'tie' if abs(cx - cy) <= TIME_TIE else 'x' if cx < cy else 'y'
    if ox != oy:
        return 'x' if ox else 'y'
    return compare_values(bx, by)


# ── marks: circles (fillstyle) and squares (patches), also used in the legends ─
CIRCLE_FILL = {'both': dict(mfc=MARK), 'none': dict(mfc='white'),
               'x_only': dict(mfc=MARK, fillstyle='top', markerfacecoloralt='white'),
               'y_only': dict(mfc=MARK, fillstyle='bottom', markerfacecoloralt='white')}


def circle(kind, ms=7, c=None):
    c = c or MARK
    fill = {k: {**v, 'mfc': c if v['mfc'] == MARK else v['mfc']} for k, v in CIRCLE_FILL.items()}
    return dict(marker='o', ms=ms, mew=1.1, color=c, ls='none', **fill[kind])


def diamond(kind, ms=7, c=None):
    """Bottom-row mark, in the style of the GD-vs-MIP figures (plot_scatter_gd_milp4.mark):
    filled = both have a solution, right half = only the y method, top half = only the x
    method (halves swapped from that figure, 2026-12-12). c: the color, set by which method is
    better (UB_COLORS); no red (decision of 2026-12-12: no red marks when comparing two MIP
    formulations)."""
    c = c or MARK
    fill = {'both': dict(mfc=c), 'none': dict(mfc='white'),
            'y_only': dict(mfc=c, fillstyle='right', markerfacecoloralt='white'),
            'x_only': dict(mfc=c, fillstyle='top', markerfacecoloralt='white')}[kind]
    return dict(marker='D', ms=ms, mew=1.1, color=c, ls='none', **fill)


# white arrow inside a filled square, in square units (-1..1), pointing left
ARROW_LEFT = [(-0.72, 0), (-0.08, 0.52), (-0.08, 0.2), (0.72, 0.2), (0.72, -0.2), (-0.08, -0.2),
              (-0.08, -0.52)]
SQUARE_KINDS = ['none', 'x_only', 'y_only', 'both', 'both_x', 'both_y']


def square_patches(cx, cy, half, kind, transform=None, lw=1.0, color=MARK):
    """Square centered at (cx, cy) with corners cx/half .. cx*half (log axes), or, with a
    transform, in that transform's units with half-width `half`. kind: 'none' (empty), 'x_only'
    (upper triangle filled: only the x method has a solution), 'y_only' (lower triangle filled),
    'both' (filled: same value), 'both_x' (filled, white arrow left: the x method's solution is
    better), 'both_y' (filled, white arrow down: the y method's is better)."""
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


# legend marks, sized to look alike in both rows' legends (before markerscale): circle, x and
# diamond marker sizes (a 'D' marker looks larger than an 'o' of the same size), and the squares'
# half-width as a fraction of the legend handle height
LEGEND_MS = {'o': 6.5, 'x': 6.0, 'D': 5.2}
LEGEND_SQ = 0.6


class SquareHandler(HandlerBase):
    def __init__(self, kind, color=MARK):
        super().__init__()
        self.kind, self.color = kind, color

    def create_artists(self, legend, orig, xd, yd, width, height, fontsize, trans):
        h = LEGEND_SQ * height      # half-width: the square matches the legend's other marks
        return square_patches(xd + width / 2, yd + height / 2, h, self.kind, transform=trans,
                              color=self.color)


class QuestionSquareHandler(HandlerBase):
    """Legend mark: an empty square, the size of SquareHandler's, with a question mark inside
    ("both time out": the squares' own legend breaks those instances down)."""
    def __init__(self, color=INK):
        super().__init__()
        self.color = color

    def create_artists(self, legend, orig, xd, yd, width, height, fontsize, trans):
        h = LEGEND_SQ * height
        cx, cy = xd + width / 2, yd + height / 2
        q = Text(cx, cy, '?', ha='center', va='center_baseline', fontsize=0.85 * fontsize,
                 fontweight='bold', color=self.color, transform=trans)
        return square_patches(cx, cy, h, 'none', transform=trans, color=self.color) + [q]


# marks counted in each category of the summary below each plot, as (text, square kind drawn
# after the text or None). The glyphs are the marks' shapes, in DejaVu Sans; the squares with a
# white arrow have no glyph, so they are drawn like the plot's squares. Top row: "top" = above
# the main diagonal, "right" = below it (a timed-out MILP1 is on the right edge); bottom row:
# "top" / "middle" / "bottom" = above / on / below the diagonal.
MARKS_TIME = {'x': ('top ×, top ●, ◓, ◩, ', 'both_x'), 'y': ('right ×, right ●, ◒, ◪, ', 'both_y'),
              'tie': ('middle ×, □, ■', None)}
MARKS_UB = {'x': ('top ◆, ⬘', None), 'y': ('bottom ◆, ⬗', None), 'tie': ('middle ◆, ◇', None)}
SUMMARY_MARKS = True    # list the counted marks in each summary line (False: label only)
INLINE_SQ = 4.0         # half-width (points) of a square drawn inside a summary line
SUMMARY_FONT = 10       # summary lines and counts: the size of the axis titles
SUMMARY_Y0, SUMMARY_DY = -0.25, 0.08   # first summary line and line step, in axes fractions
                                       # (first line well below the x-axis title)
BAR_FULL = 115          # count drawn as a full-length bar: the same scale in every plot
BAR_X0, BAR_LEN = 0.66, 0.24     # bar start and full length, in axes fractions
FIT_BARS = False        # one bar scale for all plots, as large as fits: no caption left of the
                        # plot's y axis, no count right of its right edge (see fit_bars)
COUNT_IN_BAR_COLOR = False       # the count after a bar in the bar's color (False: INK)
SUMMARY_LINES = 3       # summary lines per plot; each one past 3 adds SUMMARY_DY of a plot's
                        # height between the rows and below them (layout)


def cap(s):
    """First letter upper case (summary lines and legend entries), except when the first word
    is a name with its own capitalization, such as eMILP."""
    first = s.split(' ', 1)[0]
    if any(c.isupper() for c in first[1:]):
        return s
    return s[:1].upper() + s[1:]


def summary(ax, res, labels, marks, word='better', colors=None, extra=None):
    """Three right-aligned lines below the plot, one per category (x better, tie, y better),
    each with the marks it counts, a bar proportional to the count and the count. word: the
    comparative in the captions (TIME_WORD for the CPU-time row, 'better' for the objective).
    colors: bar color per category ('x', 'y', 'tie'); default MARK for all. extra: {key: caption}
    of further categories, one line each after the three (SUMMARY_LINES counts them all)."""
    c = Counter(res)
    names = {'x': f'{labels[X_METHOD]} is {word}', 'y': f'{labels[Y_METHOD]} is {word}', 'tie': 'Tie',
             **(extra or {})}
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    pt = fig.dpi / 72.0                    # display pixels per point, for measuring text
    txt = dict(fontsize=SUMMARY_FONT, color=INK, va='center')
    ax.bar_rows = []        # (caption or None if not movable, bar, count text, count), for fit_bars
    for i, key in enumerate(('x', 'tie', 'y') + tuple(extra or ())):
        # vertical axes fractions of the reference plot size: with PLOT_SCALE, the lines keep
        # their distance from the axis and from each other in inches
        y = (SUMMARY_Y0 - SUMMARY_DY * i) / PLOT_SCALE
        anchor = (BAR_X0 - 0.02, y)
        text, sq = marks.get(key, ('', None))
        caption = None
        if not SUMMARY_MARKS:
            caption = ax.text(*anchor, cap(names[key]), transform=ax.transAxes, ha='right', **txt)
        elif sq is None:
            ax.text(*anchor, cap(f'{names[key]} ({text})'), transform=ax.transAxes, ha='right',
                    **txt)
        else:
            # right to left: ")", the square, then the rest of the line
            close = ax.text(*anchor, ')', transform=ax.transAxes, ha='right', **txt)
            w = close.get_window_extent(renderer).width / pt
            # points, centered on the anchor's display position, independent of the dpi
            at = (Affine2D().scale(1 / 72.0) + fig.dpi_scale_trans
                  + ScaledTranslation(*anchor, ax.transAxes))
            cx = -(w + 1.5 + INLINE_SQ)
            for p in square_patches(cx, 0.5, INLINE_SQ, sq, transform=at, lw=0.8, color=INK):
                p.set_clip_on(False)
                ax.add_patch(p)
            ax.annotate(cap(f'{names[key]} ({text}'), anchor, xycoords='axes fraction',
                        xytext=(cx - INLINE_SQ - 1.5, 0), textcoords='offset points', ha='right',
                        **txt)
        w = BAR_LEN * c[key] / BAR_FULL
        color = (colors or {}).get(key, MARK)
        bar = ax.add_patch(Rectangle((BAR_X0, y - 0.022 / PLOT_SCALE), w, 0.044 / PLOT_SCALE,
                                     transform=ax.transAxes, facecolor=color, edgecolor='none',
                                     clip_on=False))
        num = ax.text(BAR_X0 + w + 0.015, y, str(c[key]), transform=ax.transAxes, ha='left',
                      va='center', fontsize=SUMMARY_FONT,
                      color=color if COUNT_IN_BAR_COLOR else INK,
                      # bold makes up for a color lighter than the ink
                      fontweight='bold' if COUNT_IN_BAR_COLOR else 'normal')
        ax.bar_rows.append((caption, bar, num, c[key]))
    return c


def fit_bars(fig, axes):
    """One bar scale for every summary, the largest that keeps each line inside its plot's
    horizontal extent: captions (right-aligned, 0.02 before the bars) start at or right of the
    y axis, counts (0.015 after the bars) end at or left of the plot's right edge. The bars
    start where the widest caption of all plots just fits, so they line up in every plot.
    Captions with mark lists are not moved (only the bar length is fitted). Measured in the
    drawn figure, in axes fractions (all plots have the same size)."""
    r = fig.canvas.get_renderer()
    rows = [(ax, row) for ax in axes.flat for row in getattr(ax, 'bar_rows', [])]
    frac = lambda ax, t: t.get_window_extent(r).width / ax.bbox.width
    x0 = BAR_X0
    if all(cap_ is not None for _, (cap_, *_) in rows):
        x0 = 0.02 + max(frac(ax, cap_) for ax, (cap_, *_) in rows)
    length = min((1 - x0 - 0.015 - frac(ax, num)) * BAR_FULL / n
                 for ax, (_, _, num, n) in rows if n)
    for ax, (cap_, bar, num, n) in rows:
        y = num.get_position()[1]
        w = length * n / BAR_FULL
        if cap_ is not None:
            cap_.set_position((x0 - 0.02, y))
        bar.set_x(x0)
        bar.set_width(w)
        num.set_position((x0 + w + 0.015, y))
    return x0, length


# ── top row: CPU time ────────────────────────────────────────────────────────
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
    # favors (smaller is better on both axes): left of the squares favoring x (smaller x), below
    # the squares favoring y (smaller y); the two that favor neither ('none', 'both', on the
    # diagonal) have their counts on the diagonal too, continuing the line through the two
    # squares: below left of 'none', above right of 'both'
    c, d = sq_center(), SQ_STEP
    spots = {'x_only': (c / d, c * d, 'left'), 'both': (c * d, c * d, 'above_right'),
             'none': (c / d, c / d, 'below_left'), 'y_only': (c * d, c / d, 'below'),
             'both_x': (c / d, c * d ** 3, 'left'), 'both_y': (c * d ** 3, c / d, 'below')}
    for kind, (sx, sy, side) in spots.items():
        for p in square_patches(sx, sy, SQ_HALF, kind, lw=1.2,
                                color=TIME_COLORS[SQUARE_OUTCOME[kind]]):
            ax.add_patch(p)
        label = str(both_tl[kind])
        if side in ('below_left', 'above_right'):
            # the count's ink centered on the diagonal through the square's corner, its ink box
            # clear of the corner by about the gap used on the other sides
            ink = TextPath((0, 0), label, size=10).get_extents()
            s = 3 + 0.5 * max(ink.width, ink.height)
            sgn = -1 if side == 'below_left' else 1
            corner = (sx * SQ_HALF ** sgn, sy * SQ_HALF ** sgn)
            # placed by its baseline origin, so the ink (not the text box) is what is centered
            cx, cy = ink.x0 + ink.width / 2, ink.y0 + ink.height / 2
            ax.annotate(label, corner, xytext=(sgn * s - cx, sgn * s - cy),
                        textcoords='offset points', ha='left', va='baseline', fontsize=10,
                        color=INK)
            continue
        at, off, ha, va = {'left': ((sx / SQ_HALF, sy), (-5, 0), 'right', 'center'),
                           'right': ((sx * SQ_HALF, sy), (5, 0), 'left', 'center'),
                           'below': ((sx, sy / SQ_HALF), (0, -3), 'center', 'top')}[side]
        ax.annotate(label, at, xytext=off, textcoords='offset points',
                    ha=ha, va=va, fontsize=10, color=INK)

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(T_MIN / 1.3, t_max())
    ax.set_ylim(T_MIN / 1.3, t_max())
    ax.plot([T_MIN / 1.3, TIME_LIMIT], [T_MIN / 1.3, TIME_LIMIT], color=INK2, lw=0.8, zorder=1)
    ax.axvline(TIME_LIMIT, color=INK2, lw=0.8, ls='--', zorder=1)
    ax.axhline(TIME_LIMIT, color=INK2, lw=0.8, ls='--', zorder=1)
    ax.dash_x = TIME_LIMIT
    ticks = [0.1, 1, 10, 100, TIME_LIMIT]
    ax.grid_ticks = ticks       # axes and grid are cut short by end_axes, once the value plot
                                # below sets how far past the last tick they run
    names = ['0.1', '1', '10', '100', f'{TIME_LIMIT:g}']
    ax.set_xticks(ticks)
    ax.set_xticklabels(names)
    ax.set_yticks(ticks)
    ax.set_yticklabels(names)
    ax.minorticks_off()
    ax.set_xlabel(f'{labels[X_METHOD]} CPU time (s)')
    ax.set_ylabel(f'{labels[Y_METHOD]} CPU time (s)')
    return both_tl, summary(ax, [compare_time(data_x[s], data_y[s]) for s in data_x], labels,
                            MARKS_TIME, word=TIME_WORD, colors=TIME_COLORS)


def end_axes(ax, ref):
    """Time plot ax: the axes and the grid end a little past the time limit, where the data
    ends, as if 900 were the largest value: the space beyond only holds the squares (both time
    out), so it gets no scale; the dashed lines still run across. "A little" is the stretch the
    value plot ref has past its last tick ("None"), as a fraction of the axis length (both plots
    have the same size), so both rows look alike."""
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


# ── bottom row: objective (UB) ───────────────────────────────────────────────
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
                        ha='right' if up else 'left', va='bottom' if up else 'top', fontsize=7,
                        color=INK, zorder=4)
    ax.set_xscale('log')
    ax.set_yscale('log')
    lo = min(vals) / 1.35
    lim = (lo, none_at * 1.35)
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
                   MARKS_UB, colors=UB_COLORS)


# ── GD vs. a MIP formulation, in this figure's style (CPAIOR) ────────────────
# x = a sparsified GD, y = the MIP formulation; each instance gives a pair of networks, compared
# by nonzeros (top row) and out-of-sample accuracy (bottom row). Fill: which network fits its
# training sample (GD always returns a network, its best iterate, fitted or not; the MIP
# formulation returns one only if it fits). Color: which is better, as in the rows above, except
# the instances where the MIP formulation does not fit (it has no network): a category of their
# own, in the red of plot_scatter_gd_milp4 (RED there), which is used for nothing else. Those marks
# all lie on the "None" row, where no other color can be, so position tells red from vermillion,
# which are close (OKLab x100: 8.1 normal, 3.5 deutan).
GD_FIT_KINDS = ['both', 'y_only', 'x_only', 'none']
GD_NOFIT = '#ec4647'
GD_COLORS = {**UB_COLORS, 'nofit': GD_NOFIT}


def gd_category(compare):
    """compare(rx, ry), except 'nofit' when the y method (MIP) does not fit."""
    return lambda rx, ry: 'nofit' if not ry[0] else compare(rx, ry)


def gd_mark(shape, kind, ms, c):
    """Circle (nonzeros) or diamond (accuracy), filled by which network fits."""
    return circle(kind, ms=ms, c=c) if shape == 'o' else diamond(kind, ms=ms, c=c)


def gd_fit_kind(fx, fy):
    return 'both' if fx and fy else 'none' if not fx and not fy else 'y_only' if fy else 'x_only'


def gd_pairs(ax, pts, shape, none_y):
    """pts: (x, y, fit kind, outcome) per instance; one mark per distinct tuple, colored by the
    outcome, with the number of instances beside it when above 1: away from the diagonal, or,
    on the "None" row (y == none_y), alternately above and below in order of x."""
    counts = Counter(pts)
    for (x, y, kind, out), k in counts.items():
        ax.plot(x, y, zorder=3, **gd_mark(shape, kind, 6.5, GD_COLORS[out]))
    row = sorted((x, kind, out) for (x, y, kind, out), k in counts.items() if y == none_y and k > 1)
    alt = {item: i % 2 for i, item in enumerate(row)}
    for (x, y, kind, out), k in counts.items():
        if k <= 1:
            continue
        if y == none_y:
            above = alt[(x, kind, out)] == 0
            ax.annotate(str(k), (x, y), xytext=(0, 6 if above else -6), textcoords='offset points',
                        ha='center', va='bottom' if above else 'top', fontsize=7, color=INK,
                        zorder=4)
        else:
            up = y > x
            ax.annotate(str(k), (x, y), xytext=(-4, 4) if up else (4, -4),
                        textcoords='offset points', ha='right' if up else 'left',
                        va='bottom' if up else 'top', fontsize=7, color=INK, zorder=4)


def gd_ticks(ax, ticks, names, none_at, x_has_none):
    """Same ticks on both axes; the x axis drops "None" when no x value is missing."""
    ax.set_yticks(ticks)
    ax.set_yticklabels(names)
    xt = [(t, n) for t, n in zip(ticks, names) if x_has_none or t != none_at]
    ax.set_xticks([t for t, _ in xt])
    ax.set_xticklabels([n for _, n in xt])


def plot_gd_spars(ax, dx, dy, labels, compare):
    """Top row: nonzeros, log scale, "None" (no network) beyond the largest count."""
    lx, ly = labels[X_METHOD], labels[Y_METHOD]
    vals = [r[1] for d in (dx, dy) for r in d.values() if r[1] is not None]
    vmax = max(vals)
    none_at = vmax * UB_NONE_FACTOR
    pts = [(none_at if dx[s][1] is None else dx[s][1], none_at if dy[s][1] is None else dy[s][1],
            gd_fit_kind(dx[s][0], dy[s][0]), compare(dx[s], dy[s])) for s in dx]
    gd_pairs(ax, pts, 'o', none_at)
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
    ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200) if lo <= t <= vmax] + [none_at]
    gd_ticks(ax, ticks, [str(t) for t in ticks[:-1]] + ['None'], none_at, x_has_none)
    ax.minorticks_off()
    ax.set_xlabel(f'{lx} nonzeros')
    ax.set_ylabel(f'{ly} nonzeros')
    return summary(ax, [compare(dx[s], dy[s]) for s in dx], labels, MARKS_UB,
                   word='sparser', colors=GD_COLORS, extra={'nofit': f'{ly} does not fit'})


def plot_gd_acc(ax, dx, dy, labels, compare):
    """Bottom row: out-of-sample accuracy, linear scale, "None" (no network) below the lowest."""
    lx, ly = labels[X_METHOD], labels[Y_METHOD]
    vals = [r[2] for d in (dx, dy) for r in d.values() if r[2] is not None]
    lo = math.floor(min(vals) * 10) / 10            # axis start, a multiple of 0.1
    none_at = lo - 0.12
    pts = [(none_at if dx[s][2] is None else dx[s][2], none_at if dy[s][2] is None else dy[s][2],
            gd_fit_kind(dx[s][0], dy[s][0]), compare(dx[s], dy[s])) for s in dx]
    gd_pairs(ax, pts, 'D', none_at)
    x_has_none = any(r[2] is None for r in dx.values())
    ax.set_xlim(none_at - 0.05, 1.02)
    ax.set_ylim(none_at - 0.05, 1.02)
    ax.plot([lo, 1], [lo, 1], color=INK2, lw=0.8, zorder=1)
    edge = lo - 0.06
    if x_has_none:
        ax.axvline(edge, color=INK2, lw=0.8, ls='--', zorder=1)
    ax.axhline(edge, color=INK2, lw=0.8, ls='--', zorder=1)
    ticks = [none_at] + [round(lo + 0.1 * i, 1) for i in range(int(round((1 - lo) / 0.1)) + 1)]
    gd_ticks(ax, ticks, ['None'] + [f'{t:.1f}' for t in ticks[1:]], none_at, x_has_none)
    ax.set_xlabel(f'{lx} out-of-sample accuracy')
    ax.set_ylabel(f'{ly} out-of-sample accuracy')
    return summary(ax, [compare(dx[s], dy[s]) for s in dx], labels, MARKS_UB,
                   word='more accurate', colors=GD_COLORS, extra={'nofit': f'{ly} does not fit'})


def make_gd_figure(cases, ly, legend_x, out_dir, out_name):
    """GD (x) vs. a MIP formulation (y) in this figure's style: one column per case, nonzeros
    on top, out-of-sample accuracy below, each row with its heading (TOP_TITLE, BOTTOM_TITLE),
    metric line and boxed legends. cases: (N, K, GD key in its runs table, GD name in that
    column, GD folder, MIP key, MIP folder). legend_x: GD's name in the legends. Comparisons as
    in plot_scatter_gd_milp4: nonzeros, a network that fits beats one that does not, then fewer
    nonzeros (neither fits: tie); accuracy, higher is better, a network beats none."""
    import plot_scatter_gd_milp4 as G
    global X_METHOD, Y_METHOD
    X_METHOD, Y_METHOD = 'GD', 'MIP'
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                         'xtick.color': INK2, 'ytick.color': INK2})
    lay = layout(len(cases))
    fig, axes = plt.subplots(2, len(cases), squeeze=False, figsize=lay['figsize'])
    kinds_used = set()
    for col, (N, K, xm, lx, xfolder, ym, yfolder) in enumerate(cases):
        dx, dy = G.load(N, xfolder, xm), G.load(N, yfolder, ym)
        if set(dx) != set(dy):
            raise SystemExit(f'N={N} K={K}: the two methods do not cover the same instances')
        kinds_used |= {gd_fit_kind(dx[s][0], dy[s][0]) for s in dx}
        labels = {X_METHOD: lx, Y_METHOD: ly}
        for ax in axes[:, col]:
            ax.set_aspect('equal', adjustable='box')
            ax.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
        top = plot_gd_spars(axes[0, col], dx, dy, labels, gd_category(G.compare_spars))
        bottom = plot_gd_acc(axes[1, col], dx, dy, labels, gd_category(G.compare_acc))
        for ax in axes[:, col]:
            ax.set_title(f'N = {N}, K = {K} (n={len(dx)})', color=INK, fontsize=11,
                         pad=TITLE_PAD, loc='center', fontweight='bold')
        print(f'N={N} K={K} ({lx}): nonzeros: {ly} sparser {top["y"]}, tie {top["tie"]}, {lx} '
              f'sparser {top["x"]}; accuracy: {ly} more accurate {bottom["y"]}, tie '
              f'{bottom["tie"]}, {lx} more accurate {bottom["x"]}; {ly} does not fit '
              f'{top["nofit"]} / {bottom["nofit"]}; fits '
              f'{dict(Counter(gd_fit_kind(dx[s][0], dy[s][0]) for s in dx))}')

    wrap = len(cases) < 3
    fig.subplots_adjust(**lay['adjust'])
    fy = lay['fy']
    leg = dict(loc='lower center', frameon=False, fontsize=9, labelcolor=INK, handletextpad=0.5,
               labelspacing=0.6, columnspacing=1.8, markerscale=1.3)
    fit_text = {'both': 'both fit the training sample',
                'y_only': f'only {ly} fits the training sample',
                'x_only': f'only {legend_x} fits the training sample',
                'none': 'neither fits the training sample'}
    kinds = [k for k in GD_FIT_KINDS if k in kinds_used]      # a kind no plot uses: no entry
    outcomes = ('x', 'tie', 'y', 'nofit')
    rows = []
    for r, (shape, word, metric) in enumerate((
            ('o', 'sparser', f'Nonzero weights and biases ("None": no {ly} network; number next '
                             f'to mark: instances with that pair of values)'),
            ('D', 'more accurate', f'Out-of-sample accuracy ("None": no {ly} network; number '
                                   f'next to mark: instances with that pair of values)'))):
        y_col = axes[r, 0].get_position().y1 + 0.035 * fy
        colors = fig.legend(
            [Rectangle((0, 0), 1, 1, facecolor=GD_COLORS[k], edgecolor='none') for k in outcomes],
            [cap(f'{legend_x} is {word}'), 'Tie', cap(f'{ly} is {word}'), f'{ly} does not fit'],
            ncol=4, bbox_to_anchor=(0.5, y_col), handlelength=1.2, handleheight=0.9, **leg)
        fills = fig.legend(
            [Line2D([], [], **gd_mark(shape, k, LEGEND_MS[shape], INK)) for k in kinds],
            [cap(fit_text[k]) for k in kinds], ncol=2 if wrap and len(kinds) > 2 else len(kinds),
            bbox_to_anchor=(0.5, y_col + 0.024 * fy), **leg)
        rows.append((fills, colors, metric))

    dpi0 = fig.dpi
    fig.set_dpi(PNG_DPI)
    fig.canvas.draw()
    if FIT_BARS:
        fit_bars(fig, axes)
    # boxes as in make_figure: the bottom row's gap between its two blocks (ink to ink) spaces
    # both rows, and pads each box by half of it
    gap = legend_ink(fig, [rows[1][0]])[2] - legend_ink(fig, [rows[1][1]])[3]
    Hpx = fig.bbox.height
    fills, colors, _ = rows[0]
    dy = legend_ink(fig, [colors])[3] + gap - legend_ink(fig, [fills])[2]
    a = fills.get_bbox_to_anchor()
    fills.set_bbox_to_anchor((0.5, (a.y0 + dy) / Hpx), transform=fig.transFigure)
    fig.canvas.draw()
    for (fills, colors, metric), title, highlight in zip(
            rows, (TOP_TITLE, BOTTOM_TITLE), (TOP_TITLE_HIGHLIGHT, BOTTOM_TITLE_HIGHLIGHT)):
        box_top = legend_box(fig, [fills, colors], pad=gap / 2)
        heading(fig, fills, metric, title, highlight, above=box_top + gap / 2)
    fig.set_dpi(dpi0)

    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, out_name)
    fig.savefig(stem + '.png', dpi=PNG_DPI, bbox_inches='tight', pad_inches=BORDER_INCHES)
    vector_highlights(fig)
    fig.savefig(stem + '.eps', bbox_inches='tight', pad_inches=BORDER_INCHES)
    plt.close(fig)
    print(f'saved {stem}.png / .eps')


def main():
    global X_METHOD, Y_METHOD, CASES, OUT_NAME
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--figure', choices=list(FIGURES) + ['all'], default='all')
    ap.add_argument('--label', action='append', default=[], metavar='METHOD=NAME',
                    help=f'rename a method in the plots; methods: {", ".join(LABELS)}')
    ap.add_argument('--out_dir', default=os.path.join(RESULTS, 'scatter_plots'))
    args = ap.parse_args()
    labels = dict(LABELS)
    for kv in args.label:
        k, _, v = kv.partition('=')
        if k not in labels:
            ap.error(f'--label {kv}: unknown method {k!r}')
        labels[k] = v
    for name in (FIGURES if args.figure == 'all' else [args.figure]):
        X_METHOD, Y_METHOD, OUT_NAME = FIGURES[name]
        CASES = [(N, K, {m: FOLDERS[m][(N, K)] for m in (X_METHOD, Y_METHOD)})
                 for N, K in CASE_LIST]
        missing = [f for _, _, fs in CASES for f in fs.values()
                   if not os.path.exists(os.path.join(RESULTS, f, f'runs{_sfx(f)}.csv'))]
        if missing:
            print(f'figure {name}: skipped, no runs yet in {", ".join(sorted(set(missing)))}')
            continue
        print(f'figure {name}:')
        make_figure(labels, args.out_dir)


def legend_ink(fig, legends):
    """Ink extent (x0, x1, y0, y1, display pixels) of some legends, found in the drawn figure's
    pixels inside the legends' extents. The extents themselves carry uneven internal spacing
    (handle boxes, line heights): a box built from them had padding from 16 to 35 px at 200 dpi.
    The figure must have been drawn at the resolution it is saved."""
    r = fig.canvas.get_renderer()
    bb = Bbox.union([lg.get_window_extent(r) for lg in legends])
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].min(axis=2)
    Hpx = img.shape[0]
    r0, r1 = max(int(Hpx - bb.y1) - 2, 0), int(Hpx - bb.y0) + 3
    c0, c1 = max(int(bb.x0) - 2, 0), int(bb.x1) + 3
    ink = img[r0:r1, c0:c1] < 245
    rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    return (c0 + cols[0], c0 + cols[-1] + 1, Hpx - (r0 + rows[-1] + 1), Hpx - (r0 + rows[0]))


def legend_box(fig, legends, inner=None, pad=None, nest=None):
    """A thin rectangle around a row's legends, LEGEND_BOX_PAD points from their ink on every
    side, so they read as one group, apart from the heading above and the plots below.
    inner: legends (among `legends`) that get a box of their own inside, with the same padding;
    the outer box then keeps LEGEND_BOX_NEST times LEGEND_BOX_PAD of clear space around the
    inner box, so one is clearly inside the other. pad: padding in display pixels (default
    LEGEND_BOX_PAD points); nest: clear space around the inner box in paddings (default
    LEGEND_BOX_NEST)."""
    if pad is None:
        pad = LEGEND_BOX_PAD * fig.dpi / 72.0
    if nest is None:
        nest = LEGEND_BOX_NEST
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
        # the inner box's line counts as ink of the outer group, kept LEGEND_BOX_NEST times the
        # padding away from the outer box
        extra = lw / 2 + (nest - 1) * pad
        x0, x1 = min(x0, i0 - extra), max(x1, i1 + extra)
        y0, y1 = min(y0, j0 - extra), max(y1, j1 + extra)
    draw(x0 - pad, x1 + pad, y0 - pad, y1 + pad)
    return y1 + pad + lw / 2              # top of the outer box's line (display pixels)


def heading(fig, legend, metric_text, title, highlight=None, above=None):
    """Above a row's first legend: the line "Metric: <metric_text>", TOP_METRIC_GAP points above
    the legend's entries, and the bold heading TOP_TITLE_GAP points above that line, with the
    first occurrence of the word `highlight` (if any) in HIGHLIGHT_COLOR. The figure must have
    been drawn (legends are placed only then). above: instead, the metric line's ink starts this
    high (display pixels), e.g. a legend box's top plus the box's inner margin."""
    r = fig.canvas.get_renderer()
    px = fig.dpi / 72.0                     # display pixels per point
    y_metric = (above if above is not None
                else legend.get_window_extent(r).y1 + TOP_METRIC_GAP * px)
    metric = fig.text(0.5, y_metric / fig.bbox.height, f'Metric: {metric_text}', ha='center',
                      va='bottom', fontsize=10, color=INK)
    if above is not None:                   # text is placed by its box: move its ink to above
        fig.canvas.draw()
        dy = above - legend_ink(fig, [metric])[2]
        metric.set_position((0.5, (y_metric + dy) / fig.bbox.height))
    y = (metric.get_window_extent(r).y1 + TOP_TITLE_GAP * px) / fig.bbox.height
    kw = dict(va='bottom', fontsize=TOP_TITLE_FONT, fontweight='bold')
    if not highlight or highlight not in title:
        fig.text(0.5, y, title, ha='center', color=INK, **kw)
        return
    # the word is drawn in HIGHLIGHT_TEXT on a HIGHLIGHT_COLOR rectangle that reaches halfway to
    # the ink of the words on either side, with the same margin above and below the word's ink.
    # One text cannot mix colors, and pieces placed side by side drift (text is aligned by its
    # ink, so a piece starting with 'f' shifts by the letter's side bearing). Instead, layers that
    # start at the same left edge, where common prefixes are laid out identically: the whole
    # heading in ink, the rectangle over it, and the heading up to the end of the word in the
    # highlight text color, clipped to the rectangle
    i = title.index(highlight)
    j = i + len(highlight)
    full = fig.text(0.5, y, title, ha='center', color=INK, **kw)
    left = full.get_window_extent(r).x0 / fig.bbox.width
    full.set_position((left, y))
    full.set_ha('left')
    words = word_ink(fig, full, len(title.split()))
    # indices of the highlighted words (first, last): a highlight may span several words
    k = (len(title[:i].split()), len(title[:i].split()) + len(highlight.split()) - 1)
    W, H = fig.bbox.width / fig.dpi, fig.bbox.height / fig.dpi   # inches
    box = Rectangle((0, 0), 1, 1, transform=Affine2D().scale(1 / W, 1 / H) + fig.transFigure,
                    facecolor=HIGHLIGHT_COLOR, edgecolor='none', zorder=full.get_zorder() + 0.1)
    fit_highlight(box, words, k)
    fig.add_artist(box)
    word = fig.text(left, y, title[:j], ha='left', color=HIGHLIGHT_TEXT,
                    zorder=full.get_zorder() + 0.2, **kw)
    word.set_clip_path(box)
    # for vector output (EPS), whose glyphs are laid out without hinting: see vector_highlights
    fig.highlights = getattr(fig, 'highlights', []) + [(box, full, words, k, left * W)]


def fit_highlight(box, words, k):
    """Set the highlight rectangle around words k = (first, last): horizontally halfway into the
    gaps to the ink of the words on either side, and the same margin (the two half gaps
    averaged) above and below the words' ink. words: ink boxes (x0, x1, y0, y1) in inches."""
    a, b = k
    x0, x1 = words[a][0], words[b][1]
    y0, y1 = min(w[2] for w in words[a:b + 1]), max(w[3] for w in words[a:b + 1])
    gl = x0 - words[a - 1][1] if a > 0 else None
    gr = words[b + 1][0] - x1 if b + 1 < len(words) else None
    gl = gl if gl is not None else gr
    gr = gr if gr is not None else gl
    m = (gl + gr) / 4                       # half the gap, averaged over both sides, for top/bottom
    box.set_bounds(x0 - gl / 2, y0 - m, (x1 - x0) + (gl + gr) / 2, (y1 - y0) + 2 * m)


def vector_highlights(fig):
    """Refit the highlight rectangles for vector output. The PNG is rendered with hinting, which
    moves glyphs by fractions of a pixel that add up along a line; vector backends (PS, PDF,
    SVG) place glyphs by their unhinted advances, so the words sit elsewhere and a box measured
    on the PNG nearly touched the next word in the EPS. TextPath uses the same unhinted layout:
    the words' ink is measured on its outlines, grouped into words like word_ink (gaps wider
    than 0.3 em). Vertical extents are kept from the PNG (no drift builds up vertically)."""
    for box, text, words, k, left in getattr(fig, 'highlights', []):
        size = text.get_fontsize()
        polys = TextPath((0, 0), text.get_text(), prop=text.get_fontproperties()).to_polygons()
        spans = sorted((p[:, 0].min(), p[:, 0].max()) for p in polys if len(p))
        runs = [list(spans[0])]
        for a, b in spans[1:]:
            if a - runs[-1][1] > 0.3 * size:
                runs.append([a, b])
            else:
                runs[-1][1] = max(runs[-1][1], b)
        if len(runs) != len(words):
            raise RuntimeError(f'vector layout: found {len(runs)} words in {text.get_text()!r}, '
                               f'expected {len(words)}')
        vec = [(left + a / 72, left + b / 72, w[2], w[3]) for (a, b), w in zip(runs, words)]
        fit_highlight(box, vec, k)


def word_ink(fig, text, n_words, dpi=None):
    """Ink box (x0, x1, y0, y1, in inches from the figure's lower left corner) of each word of a
    one-line figure text, found by rendering the figure at `dpi` (default PNG_DPI: glyph positions
    shift slightly with the resolution, so measure at the one saved) and scanning the pixels inside
    the text's extent: words are the runs of inked columns separated by gaps wider than 0.3 em (in
    the bold heading, words are 0.38-0.52 em apart and letters within a word at most 0.19 em).
    Checks that `n_words` are found."""
    dpi = dpi or PNG_DPI
    dpi0 = fig.dpi
    fig.set_dpi(dpi)
    try:
        fig.canvas.draw()
        bb = text.get_window_extent(fig.canvas.get_renderer())
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3].min(axis=2)
        Hpx = img.shape[0]
        r0, r1 = max(int(Hpx - bb.y1) - 2, 0), int(Hpx - bb.y0) + 3
        c0, c1 = max(int(bb.x0) - 2, 0), int(bb.x1) + 3
        ink = img[r0:r1, c0:c1] < 245                   # any antialiased coverage counts
    finally:
        fig.set_dpi(dpi0)
    cols = np.flatnonzero(ink.any(axis=0))
    min_gap = 0.3 * text.get_fontsize() / 72 * dpi
    breaks = np.flatnonzero(np.diff(cols) > min_gap)
    starts = np.r_[cols[0], cols[breaks + 1]]
    ends = np.r_[cols[breaks], cols[-1]] + 1
    if len(starts) != n_words:
        raise RuntimeError(f'found {len(starts)} words in {text.get_text()!r}, expected {n_words}; '
                           f'gaps (em): {np.round(np.diff(cols)[breaks] / (min_gap / 0.3), 3)}')
    out = []
    for a, b in zip(starts, ends):
        rows = np.flatnonzero(ink[:, a:b].any(axis=1))
        top, bottom = r0 + rows[0], r0 + rows[-1] + 1     # pixel rows, counted from the top
        out.append(((c0 + a) / dpi, (c0 + b) / dpi, (Hpx - bottom) / dpi, (Hpx - top) / dpi))
    return out


def layout(ncols):
    """Figure size and subplots_adjust arguments. The reference layout (PLOT_SCALE 1, COL_GAP
    None) is defined in figure fractions: 4.6 in per column, 12.6 in high (plus
    BOTTOM_TITLE_INCHES with a bottom heading). Its plots are square and limited by their height.
    PLOT_SCALE makes the plots larger in both directions; every vertical gap (margins, between
    the rows, legends) keeps its reference size in inches, so the figure only grows taller.
    COL_GAP (inches) sets the space between the columns' plots; with either option the plot
    boxes are exactly as wide as the plots (no horizontal slack). Returns figsize, adjust and fy:
    the factor turning reference figure fractions into this figure's (vertical offsets)."""
    wrap = ncols < 3
    W0 = 4.6 * ncols
    H0 = 12.6 + (BOTTOM_TITLE_INCHES if BOTTOM_TITLE else 0.0)
    room = TOP_TITLE_ROOM if TOP_TITLE else 0.0
    extra = BOTTOM_TITLE_HSPACE if BOTTOM_TITLE else 0.0    # bottom heading and column titles
    if wrap:
        adj = dict(left=0.1, right=0.97, bottom=0.12 if BOTTOM_TITLE else 0.14,
                   top=0.815 - room, wspace=0.35, hspace=1.0 + extra)
    else:
        adj = dict(left=0.06, right=0.98, bottom=0.12 if BOTTOM_TITLE else 0.14,
                   top=0.855 - room, wspace=0.3, hspace=0.86 + extra)
    if PLOT_SCALE == 1 and COL_GAP is None and SUMMARY_LINES == 3:
        return dict(figsize=(W0, H0), adjust=adj, fy=1.0)
    # reference boxes (inches) and the square plot in each
    bw0 = W0 * (adj['right'] - adj['left']) / (ncols + adj['wspace'] * (ncols - 1))
    bh0 = H0 * (adj['top'] - adj['bottom']) / (2 + adj['hspace'])
    side0 = min(bw0, bh0)
    side = side0 * PLOT_SCALE
    # summary lines past 3: one line step each (inches, as summary() places them) between the
    # rows and below the bottom row
    more = (SUMMARY_LINES - 3) * SUMMARY_DY * side0
    # vertical: box height grows by as much as the plot; gaps keep their inches
    bh = bh0 + (side - side0)
    # plus blank headroom above everything, cropped when saved: the headings, placed above the
    # legends, must stay on the canvas, where their ink is measured
    H = H0 + 2 * (bh - bh0) + HEADROOM + 2 * more
    vgap = adj['hspace'] * bh0 + more
    # horizontal: margins to the plots as in the reference; boxes as wide as the plots
    lm = adj['left'] * W0 + (bw0 - side0) / 2
    rm = (1 - adj['right']) * W0 + (bw0 - side0) / 2
    gap = COL_GAP if COL_GAP is not None else adj['wspace'] * bw0 + (bw0 - side0)
    W = lm + ncols * side + (ncols - 1) * gap + rm
    return dict(figsize=(W, H), fy=H0 / H,
                adjust=dict(left=lm / W, right=1 - rm / W, wspace=gap / side,
                            bottom=(adj['bottom'] * H0 + more) / H,
                            top=1 - ((1 - adj['top']) * H0 + HEADROOM) / H,
                            hspace=vgap / bh))


def make_figure(labels, out_dir):
    lx, ly = labels[X_METHOD], labels[Y_METHOD]

    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                         'xtick.color': INK2, 'ytick.color': INK2})
    lay = layout(len(CASES))
    fig, axes = plt.subplots(2, len(CASES), squeeze=False, figsize=lay['figsize'])
    circles_used = set()        # circle kinds drawn in some plot (one method times out)
    for col, (N, K, folders) in enumerate(CASES):
        dx = load(N, folders[X_METHOD], X_METHOD)
        dy = load(N, folders[Y_METHOD], Y_METHOD)
        if set(dx) != set(dy):
            raise SystemExit(f'N={N} K={K}: the two methods do not cover the same instances')
        circles_used |= {sol_kind(dx[s][2], dy[s][2]) for s in dx if dx[s][0] != dy[s][0]}
        for ax in axes[:, col]:
            ax.set_aspect('equal', adjustable='box')
            ax.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
        squares, top = plot_time(axes[0, col], dx, dy, labels)
        bottom = plot_ub(axes[1, col], dx, dy, labels)
        end_axes(axes[0, col], axes[1, col])
        # centered between the y axis (axes x = 0) and the dashed vertical line (time limit /
        # "None" edge), the region that holds the data; on both rows when the bottom row has its
        # own heading (it then reads as a figure of its own)
        for ax in axes[:, col] if BOTTOM_TITLE else axes[:1, col]:
            mid = ax.transLimits.transform(ax.transScale.transform((ax.dash_x, 1)))[0] / 2
            ax.set_title(f'N = {N}, K = {K} (n={len(dx)})', color=INK, fontsize=11,
                         pad=TITLE_PAD, loc='center', fontweight='bold')
            ax.title.set_x(mid)
        print(f'N={N} K={K}: time: {lx} better {top["x"]}, {ly} better {top["y"]}, tie {top["tie"]}; '
              f'objective: {lx} better {bottom["x"]}, {ly} better {bottom["y"]}, tie {bottom["tie"]}; '
              f'both time out {dict(squares)}')

    # fewer than 3 columns: the figure is too narrow for one-row legends, so each legend wraps
    # onto two rows (more room above each row of plots, wider left margin for the y labels)
    wrap = len(CASES) < 3
    fig.subplots_adjust(**lay['adjust'])
    fy = lay['fy']      # vertical offsets below are fractions of the reference figure height
    leg = dict(loc='lower center', frameon=False, fontsize=9, labelcolor=INK, handletextpad=0.5,
               labelspacing=0.6,
               columnspacing=1.8, markerscale=1.3)
    # top legends, in ink (the shapes say what happened): x and the circles, then the squares
    # from empty to filled; then, just above the plots, the three colors (which is faster)
    y_col = axes[0, 0].get_position().y1 + 0.035 * fy
    outcomes = ('x', 'tie', 'y')
    time_colors = fig.legend(
        [Rectangle((0, 0), 1, 1, facecolor=TIME_COLORS[k], edgecolor='none') for k in outcomes],
        [cap(f'{lx} is {TIME_WORD}'), 'Tie', cap(f'{ly} is {TIME_WORD}')],
        ncol=3, bbox_to_anchor=(0.5, y_col), handlelength=1.2, handleheight=0.9, **leg)
    y_top = y_col + 0.024 * fy
    time_metric = (f'CPU time ({TIME_LIMIT:g} s limit; number next to mark: instances in each square, '
                   f'where both time out)')
    xo_mark = {'opt': Line2D([], [], marker='x', ms=LEGEND_MS['x'], mew=1.2, color=INK, ls='none'),
               **{k: Line2D([], [], **circle(k, ms=LEGEND_MS['o'], c=INK))
                  for k in ('x_only', 'y_only', 'both')},
               'tl': Rectangle((0, 0), 1, 1)}
    xo_text = {'opt': 'both find an optimal solution',
               'x_only': f'only {lx} finds a solution by timeout',
               'y_only': f'only {ly} finds a solution by timeout',
               'both': 'one times out; both find a solution',
               'tl': 'both time out (see breakdown below)'}
    # a circle kind that no plot uses gets no entry. In two columns (legend filled column by
    # column): left column only x (if used) over both optimal over both time out, right column
    # only y over both have a solution
    xo = (['x_only', 'opt', 'tl', 'y_only', 'both'] if wrap
          else ['opt', 'x_only', 'y_only', 'both', 'tl'])
    xo = [k for k in xo if k in ('opt', 'tl') or k in circles_used]
    if wrap and 'x_only' not in xo:     # 2 x 2: row 1 = both optimal, both have a solution;
        xo = ['opt', 'y_only', 'both', 'tl']      # row 2 = only y, both time out
        xo = [k for k in xo if k in ('opt', 'tl') or k in circles_used]
    top_legend = fig.legend([xo_mark[k] for k in xo], [cap(xo_text[k]) for k in xo],
               handler_map={xo_mark['tl']: QuestionSquareHandler(INK)},
               ncol=2 if wrap else len(xo),
               bbox_to_anchor=(0.5, y_top + (0.045 if wrap else 0.022) * fy),
               # with a heading, the metric line is drawn separately, under the heading
               title=None if TOP_TITLE else time_metric, title_fontsize=10, **leg)
    sq_text = {'none': 'neither finds a solution', 'x_only': f'only {lx} finds a solution',
               'y_only': f'only {ly} finds a solution', 'both': 'both find solutions of the same value',
               'both_x': f"both find a solution; {lx}'s is better",
               'both_y': f"both find a solution; {ly}'s is better"}
    # one row: empty to filled. Two rows (legend filled column by column): row 1 = neither,
    # only y, only x; row 2 = same value, y better, x better
    kinds_sq = (['none', 'both', 'y_only', 'both_y', 'x_only', 'both_x'] if wrap
                else SQUARE_KINDS)
    sq = [Rectangle((0, 0), 1, 1) for _ in kinds_sq]
    sq_legend = fig.legend(
        sq, [cap(sq_text[k]) for k in kinds_sq],
        handler_map={h: SquareHandler(k, color=INK) for h, k in zip(sq, kinds_sq)},
        ncol=3 if wrap else 6, bbox_to_anchor=(0.5, y_top), **leg)
    # legends atop the second row: the four diamond fills (in ink: the fill says which method
    # has a solution), then, just above the plots, the three colors (which method is better)
    kinds = ['none', 'x_only', 'y_only', 'both']
    # with column titles on the bottom row, its legends sit as high above it as the top ones do
    y_mid = axes[1, 0].get_position().y1 + (0.035 if BOTTOM_TITLE else 0.012) * fy
    ub_colors = fig.legend(
        [Rectangle((0, 0), 1, 1, facecolor=UB_COLORS[k], edgecolor='none') for k in outcomes],
        [cap(f'{lx} is better'), 'Tie', cap(f'{ly} is better')],
        ncol=3, bbox_to_anchor=(0.5, y_mid), handlelength=1.2, handleheight=0.9, **leg)
    if BOTTOM_TITLE:
        ub_metric = ('Solution value ("None": no solution; number next to mark: instances with that pair '
                     'of values)')
    else:
        ub_metric = ('Objective of the solution found ("None": no solution; number next to mark: instances '
                     'with that pair of values)')
    d_text = {'none': 'neither finds a solution', 'x_only': f'only {lx} finds a solution',
              'y_only': f'only {ly} finds a solution', 'both': 'both find a solution'}
    # in two columns (legend filled column by column), the grid mirrors where each case sits in
    # the plot: left column x_only over both, right column none over y_only
    if wrap:
        kinds = ['x_only', 'both', 'none', 'y_only']
    bottom_legend = fig.legend(
        [Line2D([], [], **diamond(k, ms=LEGEND_MS['D'], c=INK)) for k in kinds],
        [cap(d_text[k]) for k in kinds],
        ncol=2 if wrap else 4, bbox_to_anchor=(0.5, y_mid + 0.024 * fy),
        title=None if BOTTOM_TITLE else ub_metric, title_fontsize=10, **leg)

    if TOP_TITLE or BOTTOM_TITLE or LEGEND_BOX or FIT_BARS:
        # measured at the PNG's resolution: text widths change slightly with it, which would move
        # a heading placed by its measured left edge off center
        dpi0 = fig.dpi
        fig.set_dpi(PNG_DPI)
        fig.canvas.draw()                   # legends are placed only when drawn
        if FIT_BARS:
            fit_bars(fig, axes)
        if LEGEND_BOX:
            # the space between the bottom row's two legend blocks (diamonds, colors; ink to
            # ink) sets the spacing of both rows: the top row's three blocks are stacked that
            # far apart, upward from its colors, and every box is padded by half of it
            gap = legend_ink(fig, [bottom_legend])[2] - legend_ink(fig, [ub_colors])[3]
            Hpx = fig.bbox.height
            for lower, upper in ((time_colors, [sq_legend, top_legend]), (sq_legend, [top_legend])):
                dy = legend_ink(fig, [lower])[3] + gap - legend_ink(fig, [upper[0]])[2]
                for lg in upper:            # move the block and everything above it
                    a = lg.get_bbox_to_anchor()
                    # in fig.transFigure, like the original anchor: a bare tuple would be taken
                    # relative to fig.bbox, which bbox_inches='tight' replaces when saving
                    lg.set_bbox_to_anchor((0.5, (a.y0 + dy) / Hpx), transform=fig.transFigure)
                fig.canvas.draw()
            # the squares (the breakdown of "both time out") get a box of their own inside; the
            # outer box keeps the same margin from the inner box's lines as from the ink
            top_box = legend_box(fig, [top_legend, sq_legend, time_colors], inner=[sq_legend],
                                 pad=gap / 2, nest=1)
            bottom_box = legend_box(fig, [bottom_legend, ub_colors], pad=gap / 2)
        if TOP_TITLE:
            # with boxes: as much space between a box and its metric line as inside the box
            heading(fig, top_legend, time_metric, TOP_TITLE, TOP_TITLE_HIGHLIGHT,
                    above=top_box + gap / 2 if LEGEND_BOX else None)
        if BOTTOM_TITLE:
            heading(fig, bottom_legend, ub_metric, BOTTOM_TITLE, BOTTOM_TITLE_HIGHLIGHT,
                    above=bottom_box + gap / 2 if LEGEND_BOX else None)
        fig.set_dpi(dpi0)

    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, OUT_NAME)
    # only a thin white border around the content, so the figure drops into a document as is
    fig.savefig(stem + '.png', dpi=PNG_DPI, bbox_inches='tight', pad_inches=BORDER_INCHES)
    vector_highlights(fig)          # glyphs sit elsewhere without hinting: refit the boxes
    fig.savefig(stem + '.eps', bbox_inches='tight', pad_inches=BORDER_INCHES)
    plt.close(fig)
    print(f'saved {stem}.png / .eps')


if __name__ == '__main__':
    main()
