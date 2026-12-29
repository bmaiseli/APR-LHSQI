"""Tables 2 and 4 of the paper, from the saved scores (no images needed; a few minutes).

    python scripts/make_tables.py [--no-intervals] [--scores FOLDER]

Table 2: SROCC, KROCC and PLCC of all methods. Table 4: SROCC of v1, v2, v3 and the ablation (mean and standard deviation over five
training seeds) and their differences with 95% bootstrap intervals (resampling of the reference images).
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from common import CLASSICAL, DATA, LEARNED, PROPOSED, RESULTS, TESTS, reference_groups, scores, subjective
from apr_lhsqi.stats import krocc, plcc, srocc


def ablation(db, folder):
    """scores of v2 without constraints and identity rows, and with the scoring rule of v1 (all training seeds)"""
    if folder:
        t = pd.read_csv(os.path.join(folder, f'apr_lhsqi_ablation_{db}.csv')).set_index('name').loc[subjective(db).name]
        return t[[c for c in t if c.startswith('seed')]].values
    return np.load(os.path.join(DATA, 'ablation', 'component_scores.npz'))[f'v2_ablation|{db}']


def table2(folder):
    rows = []
    for db in TESTS:
        y, S = subjective(db).mos.values, scores(db, folder)
        for m in CLASSICAL + LEARNED + PROPOSED + ['TOPIQ']:
            if m in S:
                r = np.array([(srocc(q, y), krocc(q, y), plcc(q, y)) for q in S[m].T])
                sd = r.std(0, ddof=1) if len(r) > 1 else [np.nan] * 3
                rows.append((db, m, len(r), *r.mean(0), *sd))
        print('  computed', db, flush=True)
    return pd.DataFrame(rows, columns=['database', 'method', 'seeds', 'SROCC', 'KROCC', 'PLCC', 'SROCC_sd', 'KROCC_sd', 'PLCC_sd'])


def intervals(folder):
    """differences of the mean SROCC, with 95% percentile intervals; 2,000 resamples (1,000 for PIPAL)"""
    rng, rows = np.random.default_rng(20261226), []
    pairs = [('v2', 'v1'), ('v3', 'v1'), ('v3', 'v2'), ('v3', 'TOPIQ'), ('ablation', 'v2')]
    full = lambda m: m if m == 'TOPIQ' else f'APR-LHSQI {m}'
    for db in TESTS:
        t, S = subjective(db), scores(db, folder); y, G = t.mos.values, reference_groups(t.refname)
        S = {m: S[full(m)] for m in ('v1', 'v2', 'v3', 'TOPIQ')}; S['ablation'] = ablation(db, folder)
        sign = {m: np.sign(spearmanr(q[:, 0], y)[0]) for m, q in S.items()}

        def mean_srocc(m, i=slice(None)):
            r = rankdata(y[i]); return np.mean([sign[m] * np.corrcoef(rankdata(q), r)[0, 1] for q in S[m][i].T])
        B = []
        for _ in range(1000 if db == 'PIPAL' else 2000):
            i = np.concatenate([G[k] for k in rng.integers(0, len(G), len(G))]); B.append({m: mean_srocc(m, i) for m in S})
        B, point = pd.DataFrame(B), {m: mean_srocc(m) for m in S}
        for a, b in pairs:
            lo, hi = np.percentile(B[a] - B[b], [2.5, 97.5]); rows.append((db, f'{a} - {b}', point[a] - point[b], lo, hi, lo > 0 or hi < 0))
        print('  resampled', db, flush=True)
    return pd.DataFrame(rows, columns=['database', 'difference', 'SROCC', 'low', 'high', 'interval_excludes_zero'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--no-intervals', action='store_true', help='skip the bootstrap intervals')
    ap.add_argument('--scores', help='folder with your own apr_lhsqi_<version>_<database>.csv files (from train.py)')
    a = ap.parse_args()
    T = table2(a.scores); T.to_csv(f'{RESULTS}/table2_performance.csv', index=False)
    order = [m for m in CLASSICAL + LEARNED + PROPOSED + ['TOPIQ']]
    wide = T.pivot(index='method', columns='database', values=['SROCC', 'KROCC', 'PLCC']).swaplevel(axis=1).loc[order]
    print('\nTable 2')
    print(wide[[(d, c) for d in TESTS for c in ('SROCC', 'KROCC', 'PLCC')]].round(3).to_string(na_rep='-'))
    P = T[T.method.isin(PROPOSED)]
    print('\nTable 4: SROCC, mean +/- standard deviation over the training seeds')
    print(P.assign(v=[f'{m:.3f} +/- {s:.3f}' for m, s in zip(P.SROCC, P.SROCC_sd)]).pivot(index='method', columns='database', values='v')[TESTS].to_string())
    r = {db: [srocc(q, subjective(db).mos.values) for q in ablation(db, a.scores).T] for db in TESTS}
    print('Ablation      ', '  '.join(f'{db} {np.mean(v):.3f} +/- {np.std(v, ddof=1) if len(v) > 1 else np.nan:.3f}' for db, v in r.items()))
    if not a.no_intervals:
        D = intervals(a.scores); D.to_csv(f'{RESULTS}/table4_differences.csv', index=False)
        print('\nTable 4: differences with 95% bootstrap intervals'); print(D.round(3).to_string(index=False))
    print('\nSaved in', RESULTS)
