"""Markdown table rows for the THURSDAY report (run_thursday.py --steps report).

Copied unchanged from run_milp5.py in the development repository (experiments 14-15), which
is not part of this repository: overview_rows gives one row per method, paired_row compares
two methods on the same samples.
"""
import math
import statistics as st


def sign_p(w, l):
    n = w + l
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n)


def fmt(x, f):
    return format(x, f) if x is not None else '–'


def overview_rows(N, K, named):
    rows = []
    S = sorted(next(iter(named.values())))
    for name, rr in named.items():
        g = [rr[s] for s in S]
        fit = [r for r in g if r['fit'] == '1']
        sp = [float(r['spars']) for r in fit]
        oos = [float(r['oos_acc']) for r in g if r['oos_acc'] not in ('', None)]
        rows.append(f"| {N} (K = {K}) | {name} | {len(fit)}/{len(g)} | "
                    f"{fmt(st.mean(sp) if sp else None, '.1f')} | "
                    f"{fmt(st.mean(oos) if oos else None, '.3f')} | "
                    f"{st.median(float(r['cpu_seconds']) for r in g):.0f} | "
                    f"{sum(r['status'] == 'Optimal' for r in g)} |")
    return rows


def paired_row(N, K, ra, rb, na, nb, notes):
    """B vs. A on the same samples (B = the newer formulation)."""
    S = sorted(ra)
    oa = {s: ra[s]['status'] == 'Optimal' for s in S}
    ob = {s: rb[s]['status'] == 'Optimal' for s in S}
    both = [s for s in S if oa[s] and ob[s]]
    ca = [float(ra[s]['cpu_seconds']) for s in both]
    cb = [float(rb[s]['cpu_seconds']) for s in both]
    # faster by more than 10 % and 0.5 s, to ignore timing noise
    fb = sum(y < 0.9 * x and x - y > 0.5 for x, y in zip(ca, cb))
    fa = sum(x < 0.9 * y and y - x > 0.5 for x, y in zip(ca, cb))
    geo = (math.exp(st.mean(math.log(max(y, .01) / max(x, .01)) for x, y in zip(ca, cb)))
           if both else float('nan'))
    bf = [s for s in S if ra[s]['fit'] == '1' and rb[s]['fit'] == '1']
    sb = sum(float(rb[s]['spars']) < float(ra[s]['spars']) for s in bf)
    sa = sum(float(rb[s]['spars']) > float(ra[s]['spars']) for s in bf)
    differ = [s for s in both if ra[s]['spars'] != rb[s]['spars']]
    if differ:
        notes.append(f'- {nb} vs. {na}, N = {N}, K = {K}: on {len(differ)} sample(s) proven optimal '
                     f'by both, the nonzero counts differ ({", ".join(f"{d} s{s}" for d, s in differ)}); '
                     'check whether the objectives differ too (rounding of tiny weights, section 10).')
    return (f"| {nb} vs. {na}, N = {N}, K = {K} | {sum(oa.values())} → {sum(ob.values())} | "
            f"{sum(oa[s] and not ob[s] for s in S)} / {sum(ob[s] and not oa[s] for s in S)} | "
            f"{sum(ra[s]['fit'] == '1' and rb[s]['fit'] != '1' for s in S)} / "
            f"{sum(rb[s]['fit'] == '1' and ra[s]['fit'] != '1' for s in S)} | {len(both)} | "
            f"{sum(ca):.0f} → {sum(cb):.0f} | {geo:.2f} | {fb} / {fa} ({sign_p(fb, fa):.2g}) | "
            f"{sb} / {sa} |")
