"""Figure 4 of the paper: out-of-sample accuracy of plain GD (x) vs. eMILP (y), one panel per
network width K (N = 10).

    plain GD   FRIDAY run, method "plain" (Adam on the MSE, no sparsity step)
    eMILP      SATURDAY run, method "MILP6" (W = 10, B = 100, no retries)

Each instance is one mark. An instance where eMILP found no network is drawn on the "None" row
below the axis. Comparison per instance, as in the other GD figures (plot_scatter_gd_milp4.py
and plot_scatter_milp1_milp4.gd_category):
    eMILP does not fit    eMILP has no network (counted apart)
    else                  higher out-of-sample accuracy wins; equal accuracy is a tie

Usage (from the repository root):
    python classification/plot_accuracy_plaingd_emilp.py
Output: classification/results/CPAIOR/scatter_plots/scatter_plots_plainGD_eMILP_ACCURACY.png / .eps
"""
import os
import sys
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_scatter_gd_milp4 as G  # noqa: E402

CPAIOR = os.path.join(HERE, 'results', 'CPAIOR')
N = 10
KS = (5, 10)
GD_METHOD, MIP_METHOD = 'plain', 'MILP6'
COLORS = {'x': '#d55e00', 'tie': '#999999', 'y': '#0072b2', 'nofit': '#e41a1c'}
NAMES = {'x': 'Plain GD is more accurate', 'tie': 'Tie', 'y': 'eMILP is more accurate',
         'nofit': 'eMILP does not fit'}
OUT_NAME = 'scatter_plots_plainGD_eMILP_ACCURACY'


def folders(K):
    """Run folders (relative to classification/results) of plain GD and eMILP for width K."""
    return (os.path.join('CPAIOR', 'FRIDAY', f'compare_FRIDAY_N{N}_K{K}'),
            os.path.join('CPAIOR', 'SATURDAY', f'compare_SATURDAY_N{N}_K{K}'))


def outcomes(K):
    """{(dataset, seed): (gd record, eMILP record, outcome)}; a record is
    (fits?, nonzeros or None, out-of-sample accuracy or None), as plot_scatter_gd_milp4.load."""
    gd_folder, mip_folder = folders(K)
    gd, mip = G.load(N, gd_folder, GD_METHOD), G.load(N, mip_folder, MIP_METHOD)
    if set(gd) != set(mip):
        raise SystemExit(f'K={K}: plain GD and eMILP do not cover the same instances')
    out = {}
    for s in sorted(gd):
        res = 'nofit' if not mip[s][0] else G.compare_acc(gd[s], mip[s])
        out[s] = (gd[s], mip[s], res)
    return out


def counts(K):
    """{'x': plain GD more accurate, 'tie': ..., 'y': eMILP more accurate, 'nofit': ...}"""
    c = Counter(r for _, _, r in outcomes(K).values())
    return {k: c.get(k, 0) for k in COLORS}


def plot(out_dir=os.path.join(CPAIOR, 'scatter_plots')):
    fig, axes = plt.subplots(1, len(KS), figsize=(5.2 * len(KS), 5.6))
    none_y = 0.0
    for ax, K in zip(axes, KS):
        data = outcomes(K)
        accs = [a for g, m, _ in data.values() for a in (g[2], m[2]) if a is not None]
        lo = min(accs) - 0.05
        none_y = lo - 0.07
        pairs = Counter()
        for g, m, res in data.values():
            x = g[2]
            y = m[2] if m[2] is not None else none_y
            pairs[(round(x, 4), round(y, 4), res, g[0], m[0])] += 1
        for (x, y, res, gd_fit, mip_fit), n in pairs.items():
            filled = gd_fit and mip_fit
            ax.plot(x, y, marker='D', ms=6, ls='none', mec=COLORS[res],
                    mfc=COLORS[res] if filled else 'white', mew=1.3)
            if n > 1:
                ax.annotate(str(n), (x, y), xytext=(4, 3), textcoords='offset points',
                            fontsize=7, color='#333333')
        ax.plot([lo, 1.0], [lo, 1.0], color='#555555', lw=0.8)
        ax.axhline((lo + none_y) / 2, color='#555555', lw=0.6, ls=':')
        ax.set_xlim(lo, 1.02)
        ax.set_ylim(none_y - 0.04, 1.02)
        yt = [t for t in ax.get_yticks() if lo <= t <= 1.0]
        ax.set_yticks([none_y] + yt, ['None'] + [f'{t:.1f}' for t in yt])
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True, color='#e5e5e5', lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel('Plain GD out-of-sample accuracy')
        ax.set_ylabel('eMILP out-of-sample accuracy')
        c = counts(K)
        ax.set_title(f'Accuracy for N = {N}, K = {K} (n={len(data)})\n'
                     f'{NAMES["x"]}: {c["x"]},  {NAMES["tie"]}: {c["tie"]}\n'
                     f'{NAMES["y"]}: {c["y"]},  {NAMES["nofit"]}: {c["nofit"]}',
                     fontsize=9)
    handles = ([Line2D([], [], marker='s', ls='none', color=COLORS[k], ms=8) for k in COLORS]
               + [Line2D([], [], marker='D', ls='none', mec='black', mfc='black', ms=6),
                  Line2D([], [], marker='D', ls='none', mec='black', mfc='white', ms=6)])
    labels = [NAMES[k] for k in COLORS] + ['Both fit the training sample',
                                           'Only one of them fits the training sample']
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=True, fontsize=8)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, OUT_NAME)
    fig.savefig(stem + '.png', dpi=200)
    fig.savefig(stem + '.eps')
    plt.close(fig)
    return stem + '.png'


if __name__ == '__main__':
    for K in KS:
        print(f'K = {K}:', counts(K))
    print('saved', plot())
