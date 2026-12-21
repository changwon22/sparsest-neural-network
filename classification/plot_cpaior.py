"""Figures for the CPAIOR paper, one block per (N, K) = (10, 5) and (10, 10), 900 s of CPU time.
In the paper, MINLP1 is called MINLP, MILP1 is called MILP and MILP6 is called eMILP.

Versions (EMILP_RUN; every output name ends in _<version>, e.g. _v01):
  v01  eMILP = MILP6 of the THURSDAY run: W = 10, B = 1, up to 3 retries with the bounds x10
  v02  eMILP = MILP6 of the SATURDAY run: W = 10, B = 100, no retries (a sample with no network
       within the bounds is reported as infeasible)
MINLP and MILP always come from THURSDAY (W = 10, B = 1, retries) and GD from FRIDAY.

- Scatter plots MILP vs. eMILP, in the format of plot_scatter_milp1_milp4.py (top row: CPU time;
  bottom row: objective), one column per block.
  Output: classification/results/CPAIOR/scatter_plots/scatter_plots_MILP_eMILP_<v>.png / .eps
- Performance profiles of MINLP, MILP and eMILP, in the format of plot_performance_profiles.py
  (solved within the time, then optimality gap at the time limit), one row per block.
  Output: classification/results/CPAIOR/performance_profiles/performance_profiles_MINLP_MILP_eMILP_<v>.png / .eps
- Scatter plots of eMILP vs. the best sparsified GD (nonzeros, out-of-sample accuracy).
  Output: classification/results/CPAIOR/scatter_plots/scatter_plots_bestpGD_eMILP_sparsity_accuracy_<v>.png / .eps
An eMILP run proven infeasible within its bounds (v02) has no network: it is drawn like a run
that ends without a solution (scatter: at the time limit, "None"; profiles: never counted).

Usage (from the repository root):
    python classification/plot_cpaior.py [--version v01 v02] [scatter profiles gd]
(default: every version, every figure)
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_scatter_milp1_milp4 as S  # noqa: E402
import plot_performance_profiles as P  # noqa: E402
import plot_scatter_gd_milp4 as G  # noqa: E402

CPAIOR = os.path.join(HERE, 'results', 'CPAIOR')
THURSDAY = os.path.join('CPAIOR', 'THURSDAY')         # relative to classification/results, as S expects
BLOCKS = [(10, 5), (10, 10)]
# the run eMILP (MILP6) comes from, per version of the figures and tables
EMILP_RUN = {'v01': 'THURSDAY', 'v02': 'SATURDAY'}


def run_folder(tag, N, K):
    """A CPAIOR run's folder for one block, relative to classification/results."""
    return os.path.join('CPAIOR', tag, f'compare_{tag}_N{N}_K{K}')
NAMES = {'MILP1': 'MILP', 'MILP6': 'eMILP'}
TIME_LIMIT = 900.0
GAP_PAD = 0.02          # gap panel: axis runs to gmax x (1 + GAP_PAD)
# legend box of the profiles, in points, as measured in the scatter figure at 200 dpi: padding
# from the ink 20 px, and 34 px from the box to the column titles below it
PROFILE_LEGEND_PAD = 20 * 72 / 200
PROFILE_LEGEND_CLEAR = 34 * 72 / 200
# points from the first block's x-axis titles to the second block's title (ink to ink): the
# scatter figure's band between its rows, 97 px at 200 dpi
PROFILE_ROW_GAP = 97 * 72 / 200

# performance profiles: eMILP and MILP keep their colors from the scatter plots (the y and x
# method there); MINLP is a dark red, past MILP's orange as seen from eMILP's blue, since MILP is
# between the other two. Checked for color vision deficiency (OKLab distance x100, Machado 2009):
# MINLP vs MILP >= 19 and MINLP vs eMILP >= 22 for normal, deutan, protan and tritan vision;
# contrast 9:1 on white. Line styles differ too, so color is never the only cue.
PROFILE_METHODS = ['MILP6', 'MILP1', 'MINLP1']        # legend order
PROFILE_NAMES = {'MINLP1': 'MINLP', 'MILP1': 'MILP', 'MILP6': 'eMILP'}
PROFILE_STYLE = {'MILP6': dict(color='#0072b2', linestyle='-'),
                 'MILP1': dict(color='#d55e00', linestyle='-'),
                 'MINLP1': dict(color='#8e1b1b', linestyle='-')}


def performance_profiles(v):
    """Both blocks in one figure, one above the other. Each block: time panel (solved to
    optimality within the time) joined to a gap panel (optimality gap at the time limit) at a
    dashed line, x = 900 s = 0 % gap, ticked "900 / 0%"; each panel's x title is centered under
    it; the block's title "N = .., K = .. (n=..)" is centered over both panels. v: version."""
    import matplotlib.pyplot as plt
    from PIL import Image
    P.TAG, P.TIME_LIMIT = 'THURSDAY', TIME_LIMIT
    P.METHODS = PROFILE_METHODS[::-1]           # drawing order: eMILP last, on top
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': P.INK2, 'axes.labelcolor': P.INK,
                         'xtick.color': P.INK2, 'ytick.color': P.INK2})
    # same saved width as the scatter figure: both go into the paper at the text width, so text,
    # ticks, grid and dashed lines (same sizes in points) then print at the same size. The
    # figure is scaled in both directions (plots keep their shape) until its tight bounding box
    # has that width; text sizes do not scale, so a few passes are needed
    scatter_png = os.path.join(CPAIOR, 'scatter_plots', f'scatter_plots_MILP_eMILP_{v}.png')
    target = Image.open(scatter_png).size[0] / S.PNG_DPI if os.path.exists(scatter_png) else None
    scale = 1.0
    for _ in range(10):
        fig = _profiles_figure(plt, v, scale)
        fig.set_dpi(S.PNG_DPI)
        fig.canvas.draw()
        width =(fig.get_tightbbox(fig.canvas.get_renderer()).width + 2 * S.BORDER_INCHES)
        if target is None or abs(width - target) < 0.2 / S.PNG_DPI:
            break
        plt.close(fig)
        scale *= target / width
    # space between the blocks: from the ink of the first block's x-axis titles to the ink of
    # the second block's title, PROFILE_ROW_GAP, as between the scatter figure's rows; the
    # plots keep their size and the figure gets shorter (cut, inches)
    cut = 0.0
    for _ in range(6):
        a0 = fig.axes[0]
        x_titles = [a0.xaxis.label, fig.axes[1].xaxis.label]
        band = (S.legend_ink(fig, x_titles)[2] - S.legend_ink(fig, [fig.texts[1]])[3]) / S.PNG_DPI
        if abs(band - PROFILE_ROW_GAP / 72) < 0.3 / S.PNG_DPI:
            break
        plt.close(fig)
        cut += band - PROFILE_ROW_GAP / 72
        fig = _profiles_figure(plt, v, scale, cut)
        fig.set_dpi(S.PNG_DPI)
        fig.canvas.draw()
    # the legend in a thin box, as the scatter figure's legends: padded PROFILE_LEGEND_PAD from
    # the ink, and the box PROFILE_LEGEND_CLEAR above the ink of the first block's title
    px = S.PNG_DPI / 72.0
    legend, title = fig.legends[0], fig.texts[0]
    lw = S.LEGEND_BOX_LW * px
    want = (S.legend_ink(fig, [title])[3] + (PROFILE_LEGEND_CLEAR + PROFILE_LEGEND_PAD) * px
            + lw)
    dy = want - S.legend_ink(fig, [legend])[2]
    a = legend.get_bbox_to_anchor()
    legend.set_bbox_to_anchor((0.5, (a.y0 + dy) / fig.bbox.height), transform=fig.transFigure)
    fig.canvas.draw()
    S.legend_box(fig, [legend], pad=PROFILE_LEGEND_PAD * px)
    out = os.path.join(CPAIOR, 'performance_profiles')
    os.makedirs(out, exist_ok=True)
    stem = os.path.join(out, f'performance_profiles_MINLP_MILP_eMILP_{v}')
    fig.savefig(stem + '.png', dpi=S.PNG_DPI, bbox_inches='tight', pad_inches=S.BORDER_INCHES)
    fig.savefig(stem + '.eps', bbox_inches='tight', pad_inches=S.BORDER_INCHES)
    plt.close(fig)
    print(f'saved {stem}.png / .eps (scale {scale:.3f} of 8 x 7.6 in)')


def _profiles_figure(plt, v, scale, cut=0.0):
    """The performance-profile figure at figsize (8, 7.6) x scale; offsets in inches. cut:
    inches taken out of the space between the blocks (and the figure height); the plots and
    the margins above and below keep their size in inches. v: version (EMILP_RUN)."""
    H0 = 7.6 * scale
    h = (0.86 - 0.08) * H0 / (2 + 0.55)           # plot height at hspace 0.55
    H = H0 - cut
    fig = plt.figure(figsize=(8 * scale, H))
    gs = fig.add_gridspec(len(BLOCKS), 2, wspace=0, hspace=(0.55 * h - cut) / h, left=0.09,
                          right=0.94, top=1 - 0.14 * H0 / H, bottom=0.08 * H0 / H)
    rows = []
    for r, (N, K) in enumerate(BLOCKS):
        # MINLP and MILP from THURSDAY; eMILP from its version's run
        tag = EMILP_RUN[v]
        data, n = P.load_case(N, [(run_folder('THURSDAY', N, K), 'THURSDAY', ['MINLP1', 'MILP1']),
                                  (run_folder(tag, N, K), tag, ['MILP6'])], 'valid')
        if set(data) != set(PROFILE_METHODS):
            raise SystemExit(f'N={N} K={K}: runs of {set(PROFILE_METHODS) - set(data)} missing')
        ax_t = fig.add_subplot(gs[r, 0])
        ax_g = fig.add_subplot(gs[r, 1], sharey=ax_t)
        gmax = P.gap_range(data)
        P.draw_case(ax_t, ax_g, data, n, PROFILE_NAMES, gmax, style=PROFILE_STYLE,
                    order=P.METHODS, end_label_x=gmax * (1 + GAP_PAD + 0.01),
                    opt_above=True)
        ax_t.set_xlim(0, TIME_LIMIT)
        ax_t.set_xticks([0, 150, 300, 450, 600, 750])       # 900 is ticked by the gap panel
        # padding after the last gap tick, so a curve's jump at 100 % is drawn at full width
        # instead of cut in half by the axis edge (as Y_HEADROOM does at the top)
        ax_g.set_xlim(0, gmax * (1 + GAP_PAD))
        step = 10 if gmax <= 50 else 20
        ticks = list(range(0, int(gmax) + 1, step))
        ax_g.set_xticks(ticks)
        ax_g.set_xticklabels([f'{x}%' for x in ticks])
        ax_g.get_xgridlines()[0].set_visible(False)        # under the dashed line
        # the joint: a dashed line at 900 s / 0 %, as the time limit in the scatter plots
        ax_g.spines['left'].set_visible(False)
        ax_g.axvline(0, color=P.INK2, lw=0.8, ls='--', zorder=1.5, clip_on=False)
        # the tick there reads "0%" (gap axis); the time limit is named at the top of the
        # dashed line instead, inside the plot (the block title above is centered on the joint),
        # in the tick labels' style, on white so that the line ends at the label
        ax_g.annotate(f'{TIME_LIMIT:g} s', (0, 1), xycoords='axes fraction', xytext=(0, -1),
                      textcoords='offset points', ha='center', va='top', fontsize=10,
                      color=P.INK2, zorder=5, annotation_clip=False,
                      bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none'))
        plt.setp(ax_g.get_yticklabels(), visible=False)
        ax_t.set_xlabel('CPU time (s)')
        ax_g.set_xlabel('Optimality gap at time limit')
        ax_g.xaxis.label.set_x(0.5 / (1 + GAP_PAD))      # centered on 0 to gmax, not the padding
        ax_t.set_ylabel('Instances solved (out of n)')
        # the same padding, in inches, left of x = 0 and below y = 0 as after 100 %: a curve
        # starting at x = 0 or lying at y = 0 (MINLP, K = 10) is then drawn at full width,
        # not cut in half by the axis edge
        W, H = fig.get_size_inches()
        pt, pg = ax_t.get_position(), ax_g.get_position()
        pad_in = pg.width * W * GAP_PAD / (1 + GAP_PAD)
        p = pad_in / (pt.width * W)
        left = TIME_LIMIT * p / (1 - p)
        ax_t.set_xlim(-left, TIME_LIMIT)
        ax_t.xaxis.label.set_x((left + TIME_LIMIT / 2) / (left + TIME_LIMIT))   # under 0-900
        q = pad_in / (pt.height * H)
        top = ax_t.get_ylim()[1]
        ax_t.set_ylim(-top * q / (1 - q), top)
        # the axes stay at x = 0 and y = 0, the padding outside them: spines at the data
        # origin, ending there; the grid drawn as segments inside the axes only (as in the
        # scatter's time plots); the curves above the spines, so a curve on y = 0 is not
        # covered by the axis line
        right = gmax * (1 + GAP_PAD)
        ax_t.spines['left'].set_position(('data', 0))
        ax_t.spines['left'].set_bounds(0, top)
        for ax, x1 in ((ax_t, TIME_LIMIT), (ax_g, right)):
            ax.spines['bottom'].set_position(('data', 0))
            ax.spines['bottom'].set_bounds(0, x1)
            for line in ax.get_lines():
                line.set_zorder(3)
            ax.grid(False)
            seg = dict(color=P.GRID, lw=0.8, zorder=0.5, solid_capstyle='butt')
            for x in ax.get_xticks():
                if 0 < x <= x1:              # none at x = 0: axis line or dashed joint there
                    ax.plot([x, x], [0, top], **seg)
            for y in ax_t.get_yticks():
                if 0 < y <= top:
                    ax.plot([0, x1], [y, y], **seg)
        rows.append((ax_t, ax_g, f'N = {N}, K = {K} (n={n})'))
    # block titles, bold as in the scatter plots, centered over both panels
    H = fig.get_figheight()
    for ax_t, ax_g, title in rows:
        a, b = ax_t.get_position(), ax_g.get_position()
        fig.text((a.x0 + b.x1) / 2, a.y1 + 0.12 / H, title, ha='center', va='bottom',
                 fontsize=11, fontweight='bold', color=P.INK)
    # one legend for both blocks, above the first title
    handles = {h.get_label(): h for h in rows[0][0].get_lines()}
    names = [PROFILE_NAMES[m] for m in PROFILE_METHODS]
    top = rows[0][0].get_position().y1
    fig.legend([handles[s] for s in names], names, loc='lower center', ncol=len(names),
               bbox_to_anchor=(0.5, top + 0.45 / H), frameon=False, labelcolor=P.INK,
               handlelength=3.2, columnspacing=2.5, fontsize=9)    # 9 pt, as the scatter's
    return fig


def scatter_milp_emilp(v):
    S.TAG, S.TIME_LIMIT = 'THURSDAY', 900.0
    S.X_METHOD, S.Y_METHOD = 'MILP1', 'MILP6'
    tag = EMILP_RUN[v]
    S.FOLDER_TAGS = {run_folder(tag, N, K): tag for N, K in BLOCKS}
    S.CASES = [(N, K, {'MILP1': run_folder('THURSDAY', N, K), 'MILP6': run_folder(tag, N, K)})
               for N, K in BLOCKS]
    S.OUT_NAME = f'scatter_plots_MILP_eMILP_{v}'
    # at 900 s the log axes span more decades, so the squares' counts come closer to the limit
    # lines: put the cluster of squares higher and extend the axes accordingly
    S.SQ_CENTER, S.T_MAX = 850.0 * 1.9, 7000.0 * 2.6
    S.TOP_TITLE = 'How often is eMILP faster (or better) than MILP, and by how much?'
    S.BOTTOM_TITLE = 'How often does eMILP find better solutions than MILP, and by how much?'
    S.TOP_TITLE_HIGHLIGHT, S.BOTTOM_TITLE_HIGHLIGHT = 'faster', 'better'
    S.LEGEND_BOX = True
    # summary lines without the lists of marks, so that the plots can be larger: 1.38 times the
    # reference size, at most as wide as before, with at least the band before the second
    # heading (107 px at 200 dpi) between the columns
    S.SUMMARY_MARKS = False
    S.FIT_BARS, S.COUNT_IN_BAR_COLOR = True, True
    S.PLOT_SCALE, S.COL_GAP = 1.38, 1.22
    S.SUMMARY_LINES = 3         # set to 4 by scatter_gd_emilp, which may have run before
    labels = dict(S.LABELS, **NAMES)
    S.make_figure(labels, os.path.join(CPAIOR, 'scatter_plots'))


FRIDAY = os.path.join('CPAIOR', 'FRIDAY')             # gradient runs, relative to classification/results
# best sparsified GD (p > 0) per K, by mean out-of-sample accuracy over the FRIDAY runs (900 s),
# checked 2026-12-12: K = 5: p = 1 (0.702; p = 0.7 0.689, 0.4 0.685, 0.1 0.679); K = 10: p = 0.7
# (0.745; p = 1 0.731, 0.4 0.742, 0.1 0.736). Same choice on the samples eMILP fits (all 115 at
# K = 5; 113 at K = 10: 0.747 for p = 0.7 vs. 0.743 for p = 0.4). Rechecked for v02 (SATURDAY
# eMILP, 2026-12-13): same choice on the samples it fits (113 at K = 5: p = 1 0.703, p = 0.7
# 0.692; all 115 at K = 10)
BEST_P = {5: '1', 10: '0.7'}


def scatter_gd_emilp(v):
    """eMILP (y) vs. the best sparsified GD (x): nonzeros (top) and out-of-sample accuracy
    (bottom), one column per block, in the layout of the MILP vs. eMILP figure (headings,
    metric lines, boxed legends, plot size, summary bars). eMILP from the THURSDAY runs, GD from
    the FRIDAY runs (same samples, 900 s each); comparisons as in plot_scatter_gd_milp4.py.
    Output: classification/results/CPAIOR/scatter_plots/scatter_plots_bestpGD_eMILP_sparsity_accuracy"""
    S.TOP_TITLE = 'How often are eMILP networks sparser than GD p networks, and by how much?'
    S.BOTTOM_TITLE = ('How often are eMILP networks more accurate than GD p networks, and by how '
                      'much?')
    S.TOP_TITLE_HIGHLIGHT, S.BOTTOM_TITLE_HIGHLIGHT = 'sparser', 'more accurate'
    S.LEGEND_BOX, S.SUMMARY_MARKS = True, False
    S.FIT_BARS, S.COUNT_IN_BAR_COLOR = True, True
    S.PLOT_SCALE, S.COL_GAP = 1.38, 1.22
    # a fourth summary line, "eMILP does not fit", in red: those instances are counted apart
    # from the other three (user's choice, 2026-12-12)
    S.SUMMARY_LINES = 4
    cases = [(N, K, f'p={BEST_P[K]}', f'GD p = {BEST_P[K]}',
              os.path.join(FRIDAY, f'compare_FRIDAY_N{N}_K{K}'),
              'MILP6', run_folder(EMILP_RUN[v], N, K)) for N, K in BLOCKS]
    S.make_gd_figure(cases, 'eMILP', 'GD p', os.path.join(CPAIOR, 'scatter_plots'),
                     f'scatter_plots_bestpGD_eMILP_sparsity_accuracy_{v}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    # default None, filled in below: newer Python versions check a list default against choices
    ap.add_argument('figures', nargs='*', choices=['scatter', 'profiles', 'gd'], default=None)
    ap.add_argument('--version', nargs='+', choices=list(EMILP_RUN), default=list(EMILP_RUN))
    args = ap.parse_args()
    args.figures = args.figures or ['scatter', 'profiles', 'gd']
    for v in args.version:
        # S keeps its settings between figures: each figure function sets every one it uses.
        # The scatter figure goes first: the profiles are saved at its width
        if 'scatter' in args.figures:
            scatter_milp_emilp(v)
        if 'profiles' in args.figures:
            performance_profiles(v)
        if 'gd' in args.figures:
            scatter_gd_emilp(v)
