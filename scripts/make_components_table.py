"""Table 5 and Figure 3 of the paper, from the saved scores of the altered models.

    python scripts/make_components_table.py [--data FOLDER]

Table 5: change in SROCC when one component of v2 or v3 is altered, with 95% bootstrap intervals (1,000 resamples of the
reference images; 300 for PIPAL). Figure 3: feature importance of v3 (three training seeds).
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.stats import rankdata

from common import DATA, RESULTS, TESTS, reference_groups, scores, subjective
from groups import GROUPS, slug

ROWS = [('v2', 'Scoring rule of v1', 'v2_scoring_rule_v1'), ('v2', 'No identity rows', 'v2_no_identity_rows'), ('v2', 'No monotonic constraints', 'v2_no_constraints')]
ROWS += [('v3', f'No {g[0].lower() + g[1:]} ({len(GROUPS[g])})', 'v3_without_' + slug(g)) for g in
         ('Frequency bands', 'Existing metrics', 'Color', 'Local statistics', 'Gradient and edges', 'Brightness and contrast', 'Pixel error')]
ROWS += [('v3', 'Existing metrics only (6)', 'existing_metrics_only')]
LABEL = {'log_blockMSE_q99': 'Blockwise error (log, 99%)', 'log_MSE': 'Global error (log)', 'GMSD_s1': 'GMSD, downsampled by 2', 'GMSD_s2': 'GMSD, downsampled by 4',
         'FSIM_C': 'FSIMc', 'MS_SSIM': 'MS-SSIM', 'chroma_sim': 'Chroma similarity', 'chroma_gain': 'Chroma gain', 'chroma_loss': 'Chroma loss',
         **{f'band{i}_{k}': f'Power {k}, band {i}' for i in range(6) for k in ('loss', 'gain')},
         **{f'vgg{k}_{a}': f'VGG stage {k}, {b}' for k in range(1, 6) for a, b in (('structure', 'structure'), ('texture', 'texture'), ('l2', 'distance (mean)'), ('l2_q95', 'distance (95%)'))}}


def mean_srocc(q, y):
    z = lambda a: (a - a.mean(0)) / a.std(0)
    return np.abs(z(rankdata(q, axis=0)).T @ z(rankdata(y)) / len(y)).mean()


def table5(folder):
    A = np.load(os.path.join(folder, 'component_scores.npz')); rng, R = np.random.default_rng(0), []
    for db in TESTS:
        t, S = subjective(db), scores(db); y, G = t.mos.values, reference_groups(t.refname)
        Q = {key: A[f'{key}|{db}'] for _, _, key in ROWS}
        for v in ('v2', 'v3'):                                                          # the same number of seeds on both sides
            Q[v] = S[f'APR-LHSQI {v}'][:, :max(Q[k].shape[1] for b, _, k in ROWS if b == v)]
        point = {m: mean_srocc(q, y) for m, q in Q.items()}; B = []
        for _ in range(300 if db == 'PIPAL' else 1000):
            i = np.concatenate([G[k] for k in rng.integers(0, len(G), len(G))]); B.append({m: mean_srocc(q[i], y[i]) for m, q in Q.items()})
        B = pd.DataFrame(B)
        for base, name, key in ROWS:
            lo, hi = np.percentile(B[key] - B[base], [2.5, 97.5])
            R.append((base, name, db, point[key], point[key] - point[base], lo, hi, bool(lo > 0 or hi < 0)))
        print('  resampled', db, flush=True)
    return pd.DataFrame(R, columns=['relative_to', 'change', 'database', 'SROCC', 'difference', 'low', 'high', 'interval_excludes_zero'])


def figure3(folder):
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'], 'font.size': 9.5, 'axes.labelsize': 10, 'xtick.labelsize': 9,
                         'ytick.labelsize': 9, 'hatch.linewidth': 1, 'axes.spines.top': False, 'axes.spines.right': False})
    I = pd.read_csv(os.path.join(folder, 'feature_importance_v3.csv')).set_index('feature'); deep = 'Deep (VGG-16)'; group = {f: g for g, m in GROUPS.items() for f in m}
    g = I.groupby(group).sum(); g = g.loc[g.mean(axis=1).sort_values().index]; f = I.loc[I.mean(axis=1).sort_values().index[-15:]]
    fig, axes = plt.subplots(1, 2, figsize=(6.05, 4.5), layout='constrained')
    for ax, T, labels, is_deep, letter in ((axes[0], g, [f'{k} ({len(GROUPS[k])})' for k in g.index], g.index == deep, 'a'),
                                           (axes[1], f, [LABEL.get(k, k) for k in f.index], np.array([group[k] == deep for k in f.index]), 'b')):
        m = T.mean(axis=1).values; y = np.arange(len(m))
        for d, color, hatch in ((False, '#7A7A7A', None), (True, '#0072B2', '////')):
            ax.barh(y[is_deep == d], m[is_deep == d], height=.68, color=color, hatch=hatch, edgecolor='white', lw=0)
        ax.errorbar(m, y, xerr=[m - T.min(axis=1), T.max(axis=1) - m], fmt='none', ecolor='black', lw=.9, capsize=2)
        ax.set_yticks(y, labels); ax.set_xlabel('Share of importance (%)'); ax.grid(axis='x', color='#DDDDDD', lw=.5); ax.set_axisbelow(True)
        ax.tick_params(axis='y', length=0); ax.set_title(letter, loc='left', fontweight='bold', x=-.9, fontsize=11)
    fig.legend(handles=[Patch(facecolor='#7A7A7A', label='Handcrafted'), Patch(facecolor='#0072B2', hatch='////', edgecolor='white', label=deep)],
               loc='outside lower center', ncols=2, frameon=False)
    fig.savefig(f'{RESULTS}/figure3_importance.png', dpi=400, bbox_inches='tight'); plt.close(fig)
    return g.mean(axis=1)[::-1]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default=os.path.join(DATA, 'ablation'), help='folder with your own results (from train_components.py)'); a = ap.parse_args()
    T = table5(a.data); T.to_csv(f'{RESULTS}/table5_components.csv', index=False)
    T['cell'] = [f'{d:+.3f}{"*" if s else ""}' for d, s in zip(T.difference, T.interval_excludes_zero)]
    print('\nTable 5: change in SROCC (*: interval excludes zero)'); print(T.pivot(index=['relative_to', 'change'], columns='database', values='cell')[TESTS].reindex([(b, n) for b, n, _ in ROWS]).to_string())
    print('\nFigure 3: share of importance by group (%)'); print(figure3(a.data).round(1).to_string()); print('\nSaved in', RESULTS)
