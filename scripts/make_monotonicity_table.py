"""Table 6 of the paper: monotonicity by design, and ordering errors of all 18 methods, from the saved scores.

    python scripts/make_monotonicity_table.py

An ordering error is a step to a more severe distortion level in which the score did not fall. Whether a metric is
monotonic by design follows from its formula, so that column is entered by hand below. The differences between v3 and the
other methods have 95% intervals from 20,000 resamples of the reference images.
"""
import numpy as np
import pandas as pd

from common import CLASSICAL, LEARNED, PROPOSED, RESULTS, scores
from make_reliability_table import severity

METHODS = CLASSICAL + LEARNED + ['TOPIQ'] + PROPOSED
LOWER_IS_BETTER = {'MAD', 'GMSD', 'NLPD', 'PieAPP', 'LPIPS-VGG', 'DISTS'}
NOT_MONOTONIC = {'GMSD', 'WaDIQaM-FR', 'PieAPP', 'AHIQ', 'TOPIQ', 'APR-LHSQI v1'}
NOTE = {'FSIMc': 'for fixed pooling weights', 'VSI': 'for fixed pooling weights',
        'MAD': 'except when the detection error is more than about 2,200 times the appearance error'}

if __name__ == '__main__':
    parts = []
    for db in ('LIVE', 'CSIQ', 'TID2013'):
        t, keep = severity(db); S = scores(db); C = {}
        for m in METHODS:
            C[m] = [f'{m}#{i}' for i in range(S[m].shape[1])]
            t[C[m]] = -S[m] if m in LOWER_IS_BETTER else S[m]
        t = t[keep].sort_values(['refname', 'type', 'level'], kind='stable'); g = t.groupby(['refname', 'type'])
        d = g[sum(C.values(), [])].diff()[g.cumcount() > 0]
        d = d[~(d[C['APR-LHSQI v2'] + C['APR-LHSQI v3'] + C['TOPIQ']] == 0).all(axis=1)]      # steps between two identical image files
        e = pd.DataFrame({m: (d[C[m]] >= 0).mean(axis=1) for m in METHODS}); e['db'], e['ref'] = db, t.refname.loc[d.index]
        parts.append(e)
    E = pd.concat(parts); rng = np.random.default_rng(1); errors = steps = 0
    for _, x in E.groupby('db'):
        g = x.groupby('ref')[METHODS].sum().values; n = x.groupby('ref').size().values
        w = rng.multinomial(len(n), np.ones(len(n)) / len(n), size=20000); errors = errors + w @ g; steps = steps + w @ n
    rate = 100 * errors / steps[:, None]; v3 = METHODS.index('APR-LHSQI v3'); r = 100 * E[METHODS].mean()
    lo, hi = np.percentile(rate[:, [v3]] - rate, [2.5, 97.5], axis=0)
    T = pd.DataFrame({'monotonic_by_design': ['no' if m in NOT_MONOTONIC else 'yes' for m in METHODS], 'ordering_errors_percent': r.values,
                      'v3_minus_method': r['APR-LHSQI v3'] - r.values, 'low': lo, 'high': hi, 'note': [NOTE.get(m, '') for m in METHODS]},
                     index=pd.Index(METHODS, name='method'))
    T.to_csv(f'{RESULTS}/table6_monotonicity.csv')
    print(f'Table 6 ({len(E):,} steps)'); print(T.round(2).to_string()); print('\nSaved in', RESULTS)
