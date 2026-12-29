"""Figures 1 and 2 of the paper: objective against subjective scores, from the saved scores.

    python scripts/make_figures.py

Gray: compared metrics; orange: TOPIQ; blue: APR-LHSQI (mean of five training seeds). The number above each panel is
SROCC. Black curves are five-parameter logistic fits, constrained to be monotonic for display.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from scipy.optimize import lsq_linear
from scipy.stats import spearmanr

from common import CLASSICAL, LEARNED, PROPOSED, RESULTS, TESTS, scores, subjective

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'], 'font.size': 8, 'axes.titlesize': 8,
                     'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .6})
AXIS = {'LIVE': 'DMOS ↓', 'CSIQ': 'DMOS ↓', 'TID2013': 'MOS ↑', 'PieAPP': 'Error score ↓', 'PIPAL': 'MOS ↑'}
Y = {d: subjective(d).mos.values for d in TESTS}; S = {d: scores(d) for d in TESTS}


def monotone_fit(x0, y):
    mu, sd = x0.mean(), x0.std(); x = (x0 - mu) / sd; q = np.argsort(x)[::max(1, len(x) // 3000)]; a, t = x[q], y[q]; s = np.sign(spearmanr(a, t)[0]); best = (np.inf,)
    for b in np.geomspace(.2, 15, 18):
        for c in np.quantile(x, np.linspace(.01, .99, 17)):
            r = lsq_linear(np.column_stack([s * (1 / (1 + np.exp(-b * (a - c))) - .5), s * a, np.ones(len(a))]), t, bounds=([0, 0, -np.inf], np.inf))
            if r.cost < best[0]:
                best = (r.cost, b, c, r.x)
    _, b, c, p = best
    return lambda z: p[0] * s * (1 / (1 + np.exp(-b * ((z - mu) / sd - c))) - .5) + p[1] * s * (z - mu) / sd + p[2]


def panel(ax, db, m, size, alpha, ticks):
    """scatter plot and fitted curve; returns SROCC and its sign"""
    q, y = S[db][m], Y[db]; x = q.mean(1); r = [spearmanr(v, y)[0] for v in q.T]
    ax.scatter(x, y, s=size, alpha=alpha, lw=0, color='#0072B2' if m in PROPOSED else '#C04E00' if m == 'TOPIQ' else '#7A7A7A', rasterized=True)
    z = np.linspace(x.min(), x.max(), 400); ax.plot(z, monotone_fit(x, y)(z), color='black', lw=1.1)
    ax.margins(x=.06); h = np.ptp(y); ax.set_ylim(y.min() - .07 * h, y.max() + .07 * h); ax.xaxis.set_major_locator(MaxNLocator(ticks))
    return np.mean(np.abs(r)), np.sign(r[0])


fig, axes = plt.subplots(3, 6, figsize=(6.3, 4.7), sharey=True, layout='constrained')
for ax, m in zip(axes.flat, CLASSICAL + LEARNED + ['TOPIQ'] + PROPOSED):
    r, sign = panel(ax, 'TID2013', m, 1.8, .3, 2); ax.set_title(f"{m}{' (dB)' if m == 'PSNR' else ''}{' ↓' if sign < 0 else ''}\n{r:.3f}")
fig.supylabel('Mean opinion score (MOS)', fontsize=9); fig.supxlabel('Objective score', fontsize=9)
fig.savefig(f'{RESULTS}/figure1_tid2013.png', dpi=400); plt.close(fig); print('saved figure 1', flush=True)

rows = LEARNED + ['TOPIQ'] + PROPOSED
fig, axes = plt.subplots(len(rows), 5, figsize=(6.3, .98 * len(rows) + .4), layout='constrained')
for i, m in enumerate(rows):
    for j, db in enumerate(TESTS):
        ax, head = axes[i, j], f'{db}\n{AXIS[db]}\n' if i == 0 else ''
        if m in S[db]:
            r, _ = panel(ax, db, m, 1 if db == 'PIPAL' else 1.8, .05 if db == 'PIPAL' else .3, 3)
            ax.yaxis.set_major_locator(MaxNLocator(3)); ax.set_title(f'{head}{r:.3f}', pad=2)
        else:
            ax.axis('off'); ax.set_title(head, pad=2); ax.text(.5, .5, 'not\nevaluated', ha='center', va='center', fontsize=7, color='#6B6B6B', transform=ax.transAxes)
        if j == 0:
            ax.set_ylabel(m.replace('APR-LHSQI ', 'APR-LHSQI\n'))
fig.supxlabel('Objective score', fontsize=9)
fig.savefig(f'{RESULTS}/figure2_databases.png', dpi=320); plt.close(fig); print('saved figure 2 in', RESULTS)
