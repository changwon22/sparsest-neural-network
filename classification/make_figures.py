"""The paper's Figs. 2-4, from the recorded runs in classification/results/CPAIOR/:

    Fig. 2  performance profiles of MINLP, MILP and eMILP, N = 10 with K = 5 and K = 10
    Fig. 3  MILP vs. eMILP per instance: CPU time and nonzeros
    Fig. 4  plain GD vs. eMILP per instance: out-of-sample accuracy

MINLP (MINLP1) and MILP (MILP1) come from the THURSDAY run, eMILP (MILP6) from the SATURDAY run
and GD from the FRIDAY run (see CPAIOR_RUNS.md).

Usage (from the repository root):
    python classification/make_figures.py
Output: figures/fig2_performance_profiles, figures/fig3_milp_vs_emilp,
figures/fig4_plaingd_vs_emilp_accuracy (.png at 200 dpi and .eps)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_scatter as S  # noqa: E402
import plot_profiles as P  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), 'figures')
BLOCKS = [(10, 5), (10, 10)]
TIME_LIMIT = 900.0
MIP_RUN, EMILP_RUN, GD_RUN = 'THURSDAY', 'SATURDAY', 'FRIDAY'
NAMES = {'MINLP1': 'MINLP', 'MILP1': 'MILP', 'MILP6': 'eMILP'}


def run_folder(tag, N, K):
    """One (N, K) block of a run, relative to classification/results."""
    return os.path.join('CPAIOR', tag, f'compare_{tag}_N{N}_K{K}')


# ── Fig. 2: performance profiles ─────────────────────────────────────────────

GAP_PAD = 0.02          # gap panel: axis runs to gmax x (1 + GAP_PAD)
# legend box: padding from the ink, in points (20 px at 200 dpi), and its distance from the
# x-axis titles' ink (34 px)
PROFILE_LEGEND_PAD = 20 * 72 / 200
ROW_LEGEND_CLEAR = 34 * 72 / 200
# eMILP and MILP keep their colors from Fig. 3; MINLP is a dark red. Checked for color vision
# deficiency (OKLab distance x100, Machado 2009): MINLP vs MILP >= 19 and MINLP vs eMILP >= 22
# for normal, deutan, protan and tritan vision; contrast 9:1 on white.
PROFILE_METHODS = ['MILP6', 'MILP1', 'MINLP1']        # legend order
DRAW_ORDER = PROFILE_METHODS[::-1]                    # eMILP last, on top
PROFILE_STYLE = {'MILP6': dict(color='#0072b2', linestyle='-'),
                 'MILP1': dict(color='#d55e00', linestyle='-'),
                 'MINLP1': dict(color='#8e1b1b', linestyle='-')}
# inches at scale 1 (the figure is then scaled to WIDTH_PX): figure width, plot height,
# margins, space between the blocks
ROW_W, ROW_PLOT_H, ROW_LEFT, ROW_RIGHT, ROW_BLOCK_GAP = 8.0, 2.2, 0.62, 0.38, 0.8
ROW_TIME_TICKS, ROW_GAP_STEP = (0, 300, 600), 50
WIDTH_PX = 1922         # saved width at 200 dpi


def fig2(stem):
    """Both blocks side by side, the legend in a box below them. Each block: a time panel
    (instances solved to optimality within the time) joined to a gap panel (optimality gap at
    the time limit) at a dashed line, x = 900 s = 0 % gap."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': P.INK2, 'axes.labelcolor': P.INK,
                         'xtick.color': P.INK2, 'ytick.color': P.INK2})
    # scale the figure (text sizes stay) until its tight bounding box has the target width
    target = WIDTH_PX / S.PNG_DPI
    scale = 1.0
    for _ in range(10):
        fig = _fig2_figure(plt, scale)
        fig.set_dpi(S.PNG_DPI)
        fig.canvas.draw()
        width = fig.get_tightbbox(fig.canvas.get_renderer()).width + 2 * S.BORDER_INCHES
        if abs(width - target) < 0.2 / S.PNG_DPI:
            break
        plt.close(fig)
        scale *= target / width
    # the legend box ROW_LEGEND_CLEAR below the ink of the x-axis titles
    px = S.PNG_DPI / 72.0
    legend = fig.legends[0]
    lw = S.LEGEND_BOX_LW * px
    x_titles = [ax.xaxis.label for ax in fig.axes]
    want = S.legend_ink(fig, x_titles)[2] - (ROW_LEGEND_CLEAR + PROFILE_LEGEND_PAD) * px - lw
    dy = want - S.legend_ink(fig, [legend])[3]
    a = legend.get_bbox_to_anchor()
    legend.set_bbox_to_anchor((0.5, (a.y1 + dy) / fig.bbox.height), transform=fig.transFigure)
    fig.canvas.draw()
    S.legend_box(fig, [legend], pad=PROFILE_LEGEND_PAD * px)
    fig.savefig(stem + '.png', dpi=S.PNG_DPI, bbox_inches='tight', pad_inches=S.BORDER_INCHES)
    fig.savefig(stem + '.eps', bbox_inches='tight', pad_inches=S.BORDER_INCHES)
    plt.close(fig)
    print(f'saved {os.path.relpath(stem)}.png / .eps')


def _fig2_figure(plt, scale):
    """The figure at scale (all ROW_* inches times scale); the legend is placed below the plots
    roughly, then exactly by fig2."""
    W, h = ROW_W * scale, ROW_PLOT_H * scale
    top_m, bottom_m = 0.55, 1.3                 # inches: block titles; x titles and legend
    H = h + top_m + bottom_m
    fig = plt.figure(figsize=(W, H))
    left, right, gap = ROW_LEFT * scale, W - ROW_RIGHT * scale, ROW_BLOCK_GAP * scale
    bw = (right - left - gap) / 2               # width of one block (two panels)
    rows = []
    for b, (N, K) in enumerate(BLOCKS):
        x0 = left + b * (bw + gap)
        gs = fig.add_gridspec(1, 2, wspace=0, left=x0 / W, right=(x0 + bw) / W,
                              bottom=bottom_m / H, top=(bottom_m + h) / H)
        ax_t = fig.add_subplot(gs[0, 0])
        ax_g = fig.add_subplot(gs[0, 1], sharey=ax_t)
        rows.append(_profile_block(fig, ax_t, ax_g, N, K, ylabel=b == 0))
    for ax_t, ax_g, title in rows:
        a, c = ax_t.get_position(), ax_g.get_position()
        fig.text((a.x0 + c.x1) / 2, a.y1 + 0.12 / H, title, ha='center', va='bottom',
                 fontsize=11, fontweight='bold', color=P.INK)
    handles = {hd.get_label(): hd for hd in rows[0][0].get_lines()}
    names = [NAMES[m] for m in PROFILE_METHODS]
    fig.legend([handles[s] for s in names], names, loc='upper center', ncol=len(names),
               bbox_to_anchor=(0.5, 0.5 / H), frameon=False, labelcolor=P.INK,
               handlelength=3.2, columnspacing=2.5, fontsize=9)
    return fig


def _profile_block(fig, ax_t, ax_g, N, K, ylabel=True):
    """One block (N, K) into a time panel ax_t joined to a gap panel ax_g.
    Returns (ax_t, ax_g, block title)."""
    import matplotlib.pyplot as plt
    data, n = P.load_case(N, [(run_folder(MIP_RUN, N, K), MIP_RUN, ['MINLP1', 'MILP1']),
                              (run_folder(EMILP_RUN, N, K), EMILP_RUN, ['MILP6'])], DRAW_ORDER)
    gmax = P.gap_range(data)
    P.draw_case(ax_t, ax_g, data, n, NAMES, gmax, style=PROFILE_STYLE, order=DRAW_ORDER,
                end_label_x=gmax * (1 + GAP_PAD + 0.01))
    ax_t.set_xlim(0, TIME_LIMIT)
    ax_t.set_xticks(list(ROW_TIME_TICKS))               # 900 is ticked by the gap panel
    # padding after the last gap tick, so a curve's jump at 100 % is drawn at full width
    ax_g.set_xlim(0, gmax * (1 + GAP_PAD))
    ticks = list(range(0, int(gmax) + 1, ROW_GAP_STEP))
    ax_g.set_xticks(ticks)
    ax_g.set_xticklabels([f'{x}%' for x in ticks])
    ax_g.get_xgridlines()[0].set_visible(False)        # under the dashed line
    # the joint: a dashed line at 900 s / 0 %, named at its top
    ax_g.spines['left'].set_visible(False)
    ax_g.axvline(0, color=P.INK2, lw=0.8, ls='--', zorder=1.5, clip_on=False)
    ax_g.annotate(f'{TIME_LIMIT:g} s', (0, 1), xycoords='axes fraction', xytext=(0, -1),
                  textcoords='offset points', ha='center', va='top', fontsize=10,
                  color=P.INK2, zorder=5, annotation_clip=False,
                  bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none'))
    plt.setp(ax_g.get_yticklabels(), visible=False)
    ax_t.set_xlabel('CPU time (s)')
    ax_g.set_xlabel('Optimality gap at time limit')
    ax_g.xaxis.label.set_x(0.5 / (1 + GAP_PAD))      # centered on 0 to gmax, not the padding
    if ylabel:
        ax_t.set_ylabel('Instances solved (out of n)')
    # the same padding, in inches, left of x = 0 and below y = 0, so curves on the axes are
    # drawn at full width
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
    # spines at the data origin; the grid as segments inside the axes only; curves above the
    # spines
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
    return ax_t, ax_g, f'N = {N}, K = {K} (n={n})'


# ── Figs. 3 and 4: scatter plots ─────────────────────────────────────────────

FONT_SCALE = 1.1 * 1.05           # fonts, relative to plot_scatter's sizes
SIDE_MARGIN = 0.05 + 0.025 * 1.1  # Fig. 3: white space on each side, fraction of the content width
# Fig. 4: white space on each side and extra space between the plots, in inches (from a
# 2272 px wide version at 200 dpi: its side margins plus 5 % of its width; 10 % of its width)
ACC_PREV_W = 2272 / S.PNG_DPI
ACC_SIDE_INCHES = (SIDE_MARGIN * (ACC_PREV_W - 2 * S.BORDER_INCHES) / (1 + 2 * SIDE_MARGIN)
                   + 0.05 * ACC_PREV_W)
ACC_COL_GAP = 1.22 + 0.10 * ACC_PREV_W


def fig3(stem):
    """MILP (x) vs. eMILP (y) per instance: CPU time (top row) and nonzeros (bottom row)."""
    S.X_METHOD, S.Y_METHOD = 'MILP1', 'MILP6'
    S.COL_GAP, S.SUMMARY_LINES, S.FONT_SCALE = 1.22, 3, FONT_SCALE
    cases = [(N, K, {'MILP1': run_folder(MIP_RUN, N, K), 'MILP6': run_folder(EMILP_RUN, N, K)})
             for N, K in BLOCKS]
    S.make_mip_figure(
        cases, NAMES, stem,
        [f'(time limit: {TIME_LIMIT:g} s; number next to mark: instances in each square, where '
         f'both time out)',
         '("None": no solution; number next to mark: instances with that pair of values)'],
        ['Runtimes for ', 'Nonzeros for '], SIDE_MARGIN)


def fig4(stem):
    """plain GD (x) vs. eMILP (y) per instance: out-of-sample accuracy; a fourth summary line
    counts the samples eMILP does not fit."""
    S.COL_GAP, S.SUMMARY_LINES, S.FONT_SCALE = ACC_COL_GAP, 4, FONT_SCALE * 1.2
    cases = [(N, K, 'plain', 'plain GD', run_folder(GD_RUN, N, K), 'MILP6',
              run_folder(EMILP_RUN, N, K)) for N, K in BLOCKS]
    S.make_gd_acc_figure(
        cases, 'eMILP', 'plain GD', stem,
        '("None": no eMILP network; number next to mark: instances with that pair of values)',
        'Accuracy for ', ACC_SIDE_INCHES)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    # this order: rcParams carry over from one figure to the next
    fig3(os.path.join(OUT, 'fig3_milp_vs_emilp'))
    fig2(os.path.join(OUT, 'fig2_performance_profiles'))
    fig4(os.path.join(OUT, 'fig4_plaingd_vs_emilp_accuracy'))
