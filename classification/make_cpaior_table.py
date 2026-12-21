"""Builds classification/results/CPAIOR/eMILP_vs_GD_<version>.md: one table contrasting eMILP with MINLP,
MILP and every gradient descent (GD) setting, on the THURSDAY / SATURDAY (MIP) and FRIDAY (GD)
runs, first as HTML (for the thick lines between blocks) and then as LaTeX. Every other method
is compared with eMILP in the same way (added MINLP and MILP on 2026-12-12).

eMILP is formulation MILP6 (MILP5b with a time limit per k' subproblem), 900 s of CPU time,
exact fit; the version picks its run (EMILP_RUN):
  v01  THURSDAY: path-weight bound W = 10, bias bound B = 1, retried with the bounds x10 (up to
       3 times) if no solution
  v02  SATURDAY: W = 10, B = 100, no retries (a sample with no network within the bounds is
       reported as infeasible)
MINLP = MINLP1 and MILP = MILP1, always from THURSDAY (exact fit, W = 10, B = 1, retries).
Unlike GD, they can end without a network: on the samples where eMILP fits but
they have none, their out-of-sample accuracy is compared with eMILP's on the samples where both
have a network ("x vs. y (n)", as for sparsity).
GD is FRIDAY: plain GD and p = 1, 0.7, 0.4, 0.1, 900 s, stopping rule of experiments 8-9 (rule-
stopped runs copied from experiments 8-9, see EXPERIMENTS.md section 18). Both runs use the same
samples: N = 10, K = 5 and K = 10, 115 samples each.

Usage (from the repository root): python classification/make_cpaior_table.py [v01|v02 ...]  (default: all)
"""
import csv
import json
import os
import statistics as st
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CPAIOR = os.path.join(HERE, 'results', 'CPAIOR')
MIP = 'MILP6'                                   # method key in runs_<TAG>.csv
N = 10
# eMILP's run per version: (tag, W, B, retries)
EMILP_RUN = {'v01': ('THURSDAY', 10, 1, True), 'v02': ('SATURDAY', 10, 100, False)}


def folder(tag, K):
    return os.path.join(CPAIOR, tag, f'compare_{tag}_N{N}_K{K}')


MIP_ALT = ['MINLP1', 'MILP1']                   # other THURSDAY formulations, vs. eMILP
METHODS = [MIP] + MIP_ALT + ['plain', 'p=1', 'p=0.7', 'p=0.4', 'p=0.1']
LABEL = {MIP: 'eMILP', 'MINLP1': 'MINLP', 'MILP1': 'MILP', 'plain': 'plain GD',
         'p=1': 'GD p = 1', 'p=0.7': 'GD p = 0.7', 'p=0.4': 'GD p = 0.4', 'p=0.1': 'GD p = 0.1'}


def load(folder, tag):
    with open(os.path.join(folder, f'runs_{tag}.csv'), encoding='utf-8') as f:
        return {(r['dataset'], r['seed'], r['method']): r for r in csv.DictReader(f)
                if int(r['N']) == N}


def mip_bounds(folder, s, tag, method=MIP):
    """(W, B) of the bound attempt that gave a MIP run's solution."""
    with open(os.path.join(folder, 'runs', f'{s[0]}_N{N}_s{s[1]}_{method}_{tag}.json')) as f:
        a = json.load(f)['attempts'][-1]
    return a['w_bound'], a['b_bound']


def gd_path_max(folder, s, m):
    """Largest |v_k w_ik| and largest |v_k b_k| of a GD run's best iterate."""
    with open(os.path.join(folder, 'runs', f'{s[0]}_N{N}_s{s[1]}_{m.replace("=", "")}_FRIDAY.json')) as f:
        b = json.load(f)['best']
    W, bias, v = np.array(b['W']), np.array(b['b']).ravel(), np.abs(np.array(b['v']).ravel())
    if W.shape[0] != len(v):
        W = W.T
    return float((np.abs(W) * v[:, None]).max()), float((np.abs(bias) * v).max())


def mean(v, f):
    return format(st.mean(v), f) if v else '–'



def build(v):
    tag, W_E, B_E, retries = EMILP_RUN[v]
    out = os.path.join(CPAIOR, f'eMILP_vs_GD_{v}.md')
    rows_out, beyond, alt_beyond = [], [], []
    for K in (5, 10):
        f_th, f_e, f_gd = folder('THURSDAY', K), folder(tag, K), folder('FRIDAY', K)
        th_runs, e_runs, gd_runs = load(f_th, 'THURSDAY'), load(f_e, tag), load(f_gd, 'FRIDAY')
        samples = sorted({k[:2] for k in e_runs if k[2] == MIP})
        gd_samples = sorted({k[:2] for k in gd_runs})
        if samples != gd_samples:
            raise SystemExit(f'K={K}: {tag} and FRIDAY cover different samples')
        for m in MIP_ALT:
            if sorted({k[:2] for k in th_runs if k[2] == m}) != samples:
                raise SystemExit(f'K={K}: {m} and {MIP} cover different samples')
        runs = {**{k: r for k, r in th_runs.items() if k[2] in MIP_ALT},
                **{k: r for k, r in e_runs.items() if k[2] == MIP}, **gd_runs}
        milp = {s: runs[s + (MIP,)] for s in samples}
        mfit = [s for s in samples if milp[s]['fit'] == '1']
        mopt = [s for s in samples if milp[s]['status'] == 'Optimal']
        for i, m in enumerate(METHODS):
            g = {s: runs[s + (m,)] for s in samples}
            fit = [s for s in samples if g[s]['fit'] == '1']
            has = [s for s in mfit if g[s]['oos_acc'] != '']   # eMILP fits, the method has a network
            oos_vs = [float(g[s]['oos_acc']) for s in has]
            oos = mean(oos_vs, '.3f')
            if len(has) < len(mfit):        # a network missing (MINLP, MILP): paired, as sparsity
                oos = (f"{oos} vs. {mean([float(milp[s]['oos_acc']) for s in has], '.3f')} "
                       f"({len(has)})")
            if m == MIP:
                sp_vs = mean([float(g[s]['spars']) for s in fit], '.1f')
                opt = f'{len(mopt)}'
                only_gd = sparser = '–'
            else:
                both = [s for s in mfit if g[s]['fit'] == '1']
                sp_vs = (f"{mean([float(g[s]['spars']) for s in both], '.1f')} vs. "
                         f"{mean([float(milp[s]['spars']) for s in both], '.1f')} ({len(both)})")
                opt = str(sum(g[s]['fit'] == '1' and float(g[s]['spars']) == float(milp[s]['spars'])
                              for s in mopt))
                only_gd = str(sum(g[s]['fit'] == '1' and milp[s]['fit'] != '1' for s in samples))
                sp_lt = [s for s in both if float(g[s]['spars']) < float(milp[s]['spars'])]
                lt_opt = [s for s in sp_lt if s in mopt]
                sparser = f'{len(sp_lt)} ({len(lt_opt)})'
                if m in MIP_ALT:
                    # the same problem as eMILP: sparser than its proven optimum is possible only
                    # with looser bounds than eMILP's (a retry x10); otherwise an error
                    for s in lt_opt:
                        (wa, ba), (we, be) = (mip_bounds(f_th, s, 'THURSDAY', m),
                                              mip_bounds(f_e, s, tag))
                        if wa <= we and ba <= be:
                            raise SystemExit(f'K={K}: {m} sparser than a proven-optimal eMILP '
                                             f'within its bounds: {s}')
                        alt_beyond.append((K, m, s, wa, ba, we, be, g[s]['spars'],
                                           milp[s]['spars']))
                    continue_gd = False
                else:
                    continue_gd = True
                for s in (lt_opt if continue_gd else []):
                    (W, B), (pw, pb) = mip_bounds(f_e, s, tag), gd_path_max(f_gd, s, m)
                    # tolerance 1e-3: GD weights at the bound (e.g. |v b| = 1.0000004) count as
                    # within
                    beyond.append((K, m, s, W, B, pw, pb, pw > W + 1e-3 or pb > B + 1e-3))
            rows_out.append((i == 0, [str(K), str(N), LABEL[m], f'{len(fit)}/{len(samples)}',
                                      sp_vs, oos, opt, only_gd, sparser]))
        n_inf = sum(milp[s]['status'] == 'NoSolution' for s in samples)
        if n_inf:
            print(f'{v} K={K}: eMILP infeasible within its bounds on {n_inf} samples')

    # GD sparser than a proven-optimal eMILP solution: outside eMILP's bounds, or (within them)
    # possible only because eMILP fits the labels exactly (f(x) = +-1) while GD only needs the sign
    n_out = sum(b[7] for b in beyond)
    n_in = len(beyond) - n_out
    print(f'{v}: GD sparser than a proven-optimal eMILP: {len(beyond)} runs; {n_out} outside '
          f'eMILP\'s bounds, {n_in} within them')
    for b in beyond:
        print(f'  K={b[0]} {b[1]:6} {b[2][0]} s{b[2][1]}: eMILP bounds W={b[3]:g} B={b[4]:g}; '
              f'GD max |v w| = {b[5]:.2f}, max |v b| = {b[6]:.2f} -> '
              f'{"outside" if b[7] else "WITHIN"}')
    for b in alt_beyond:
        print(f'  K={b[0]} {b[1]:6} {b[2][0]} s{b[2][1]}: {b[7]} vs. eMILP {b[8]}; bounds '
              f'W={b[3]:g} B={b[4]:g} (after retries) vs. eMILP W={b[5]:g} B={b[6]:g}')

    HEAD = ['K', 'N', 'method', 'fit', 'sparsity (vs. eMILP)', 'oos acc (vs. eMILP)',
            'eMILP optimal / method matches', 'method fits, eMILP not',
            'method sparser / better than eMILP']
    runs_named = 'THURSDAY and FRIDAY' if tag == 'THURSDAY' else f'THURSDAY, {tag} and FRIDAY'
    if retries:
        emilp_src = (f'from the THURSDAY run (section 17): path-weight bound W = {W_E}, bias bound '
                     f'B = {B_E} (×10 per retry if no solution). **MINLP** = MINLP1 and **MILP** '
                     '= MILP1, from the same THURSDAY run with the same settings (exact fit, '
                     'W = 10, B = 1). ')
    else:
        emilp_src = (f'from the {tag} run (section 19): path-weight bound W = {W_E}, bias bound '
                     f'B = {B_E}, no retries: a sample with no network within these bounds is '
                     'reported as infeasible. **MINLP** = MINLP1 and **MILP** = MILP1, from the '
                     'THURSDAY run (section 17): exact fit, W = 10, B = 1, ×10 per retry if no '
                     'solution, so their bounds differ from eMILP\'s here. ')
    L = [f'# eMILP vs. MINLP, MILP and gradient descent (CPAIOR runs {runs_named}; {v})', '',
         'N = 10, K = 5 and K = 10: 23 datasets, 5 samples per dataset, so 115 samples per K, the '
         'same samples as experiments 8 and 9 of the development experiment log. '
         '**eMILP** = formulation MILP6 (MILP5b with a time limit per k′ subproblem, `--exact`) '
         + emilp_src +
         '**GD** = gradient descent from the FRIDAY run (section 18), "plain" '
         'without the sparsity step; stopping rule of experiments 8–9, best iterate. Every run: '
         f'900 s of CPU time, 1 thread. Generated by `python classification/make_cpaior_table.py {v}`.', '',
         '<table>', '<thead><tr>' + ''.join(f'<th>{h}</th>' for h in HEAD) + '</tr></thead>',
         '<tbody>']
    n_head = len(L)
    for first, cells in rows_out:
        style = ' style="border-top: 3px solid"' if first and len(L) > n_head else ''
        L.append(f'<tr{style}>' + ''.join(f'<td>{c}</td>' for c in cells) + '</tr>')
    if retries:
        no_emilp = 'eMILP found no solution in 900 s.'
        alt_note = ('MINLP and MILP solve the same problem as eMILP, with the same bounds, so they '
                    'are never sparser than a proven-optimal eMILP (the script stops if they are).')
    else:
        no_emilp = ('eMILP found no solution in 900 s or is infeasible within its bounds '
                    f'(W = {W_E}, B = {B_E}).')
        alt_note = ('MINLP and MILP solve the same problem as eMILP with a tighter bias bound '
                    '(B = 1), so they can be sparser than a proven-optimal eMILP only where a '
                    'retry loosened their bounds beyond eMILP\'s (the script stops otherwise)'
                    + (f': {len(alt_beyond)} such case' + ('s' if len(alt_beyond) != 1 else '')
                       + ', ' + ', '.join(f'{LABEL[b[1]]} on {b[2][0]} s{b[2][1]} (K = {b[0]}, '
                                          f'{b[7]} vs. {b[8]} nonzeros, W = {b[3]:g}, '
                                          f'B = {b[4]:g})' for b in alt_beyond)
                       if alt_beyond else ': none occur') + '.')
    L += ['</tbody>', '</table>', '',
          '- **fit:** samples on which the method fits every training label (GD: at its best '
          'iterate).',
          '- **sparsity (vs. eMILP):** nonzero weights and biases, on the samples where both eMILP '
          'and the method fit: the method\'s mean, then eMILP\'s on the same samples, then how many '
          'samples. The eMILP row is its mean over all samples it fits.',
          '- **oos acc (vs. eMILP):** mean out-of-sample accuracy over the samples where eMILP '
          'fits, so the eMILP and GD rows of a block average over the same samples (GD always has '
          'a model; eMILP has none where it found no solution). MINLP and MILP can also end '
          'without a network; their rows give their mean, then eMILP\'s on the same samples, then '
          'how many samples (those where eMILP fits and the method has a network).',
          '- **eMILP optimal / method matches:** eMILP row: samples solved to proven optimality. '
          'Other rows: of those, the samples where the method fits with the same number of '
          'nonzeros.',
          f'- **method fits, eMILP not:** samples where the method fits and {no_emilp}',
          '- **method sparser / better than eMILP:** samples where both fit and the method has '
          'fewer nonzeros than eMILP; in parentheses, how many of them eMILP solved to proven '
          'optimality. ' + alt_note, '',
          f'**Why GD can beat a proven optimum.** eMILP is optimal among networks that fit the '
          f'labels exactly (f(x) = ±1) with path weights |v_k w_ik| ≤ W and path biases '
          f'|v_k b_k| ≤ B (features scaled to [-1, 1]; '
          + (f'W = {W_E}, B = {B_E} unless no solution was found). ' if retries
             else f'W = {W_E}, B = {B_E}). ')
          + f'GD only needs the right signs and has no bounds. Of the {len(beyond)} GD cases '
          f'counted in parentheses, {n_out} GD networks lie outside the bounds eMILP used'
          + (f' and {n_in} lie within them (at most at the bound); for those, the likely '
             f'explanation is the exact-fit requirement, which the script does not check' if n_in
             else '')
          + '. The script checks the bounds of every case and prints them.', '']
    if tag == 'THURSDAY':
        L += ['**Checked on moons, circles and blobs (2026-12-12; EXPERIMENTS.md section 17).** '
              'These three datasets account for 18 of the 19 cases; the 19th is habermans-survival '
              's23, where GD\'s path biases (about 51) exceed even the retry bound B = 10. '
              '16 of the 18 GD networks do not fit exactly: their outputs y·f range from 0.31 to '
              '1.49. The other 2 fit exactly but have path biases above B = 1 (circles s20 and s21, '
              'p = 1). Rerunning eMILP with only the sign requirement (y·f ≥ 1, W = 10, B = 1) '
              'gives a network sparser than GD\'s on every sample: 2 vs. 4 on blobs, 3 vs. 6 on '
              'moons, 6–7 vs. 8–10 on circles. The exception is circles s21, where all three GD '
              'networks have path biases above 1. Rerunning eMILP with exact fit and B = 10 gives '
              '7 (GD 7) on circles s20 and 6 (GD 7–9) on circles s21. So none of these cases '
              'contradicts eMILP\'s optimality: they come from the exact-fit requirement and from '
              'the bias bound B = 1.', '']
    else:
        L += ['**The cases in parentheses (GD):** ' + '; '.join(
            f'{LABEL[b[1]]} on {b[2][0]} s{b[2][1]} (K = {b[0]}): GD max |v w| = {b[5]:.2f}, '
            f'max |v b| = {b[6]:.2f}, {"outside" if b[7] else "within"} eMILP\'s bounds'
            for b in beyond) + '.', '']
    L += ['The thick lines between blocks need a viewer that keeps inline styles (VS Code '
          'preview does; GitHub drops them).']

    # ── LaTeX version (booktabs) ──────────────────────────────────────────────
    TEX_HEAD = ['$K$', '$N$', 'method', 'fit', 'sparsity\\\\(vs.\\ eMILP)',
                'oos acc.\\\\(vs.\\ eMILP)', 'eMILP optimal /\\\\method matches',
                'method fits,\\\\eMILP not', 'method sparser /\\\\better than eMILP']
    T = ['\\begin{table}[ht]', '\\centering', '\\small', '\\setlength{\\tabcolsep}{4pt}',
         '% needs \\usepackage{booktabs}',
         '\\begin{tabular}{rrlrrrrrr}', '\\toprule',
         ' & '.join(f'\\begin{{tabular}}[b]{{@{{}}c@{{}}}}{h}\\end{{tabular}}' for h in TEX_HEAD)
         + ' \\\\', '\\midrule']
    for k, (first, cells) in enumerate(rows_out):
        if first and k:
            T.append('\\midrule[\\heavyrulewidth]')
        T.append(' & '.join(tex_cell(c) for c in cells) + ' \\\\')
    only = 'which occur only for GD' if not alt_beyond else \
        'which occur for MINLP or MILP only after a retry with looser bounds'
    T += ['\\bottomrule', '\\end{tabular}',
          '\\caption{eMILP vs.\\ MINLP, MILP and gradient descent (GD) on 23 datasets, 5 samples '
          'per dataset, $N = 10$, 900\\,s of CPU time per run. Sparsity: mean nonzeros of each '
          'method vs.\\ eMILP on the samples where both fit (number of samples in parentheses). '
          'Out-of-sample accuracy: mean over the samples where eMILP fits; for MINLP and MILP, '
          'which may end without a network, paired with eMILP on the samples where both have '
          'one. Last column: samples where both fit and the method is sparser; in parentheses, '
          f'those eMILP solved to proven optimality, {only}: eMILP is optimal only '
          'among networks within its weight bounds that fit the labels exactly ($f(x) = \\pm 1$), '
          'while GD has no bounds and needs only the right signs.}',
          '\\label{tab:emilp-vs-gd}', '\\end{table}']
    L += ['', '## LaTeX version', '', '```latex'] + T + ['```']
    with open(out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print(f'written: {out}')


def tex_cell(c):
    c = c.replace('–', '--')
    for p in ('1', '0.7', '0.4', '0.1'):
        c = c.replace(f'GD p = {p}', f'GD $p = {p}$')
    return c.replace('vs.', 'vs.\\')


if __name__ == '__main__':
    for v in sys.argv[1:] or list(EMILP_RUN):
        if v not in EMILP_RUN:
            raise SystemExit(f'unknown version {v}; choose from {", ".join(EMILP_RUN)}')
        build(v)
