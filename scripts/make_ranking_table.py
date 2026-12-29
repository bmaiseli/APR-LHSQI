"""Table 3 of the paper: ranks of all methods by SROCC, from the saved scores.

    python scripts/make_ranking_table.py [--scores FOLDER]

The methods are ranked on the four databases on which all of them were evaluated, and the four ranks are averaged. The
95% intervals of the mean rank (resampling of the reference images, 1,000 resamples) take a few minutes; skip them with
--no-intervals.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from common import CLASSICAL, LEARNED, PROPOSED, RESULTS, reference_groups, scores, subjective

DB = ['LIVE', 'CSIQ', 'TID2013', 'PieAPP']
METHODS = CLASSICAL + LEARNED + ['TOPIQ'] + PROPOSED


def mean_srocc(q, y):
    """absolute SROCC, averaged over the training seeds"""
    z = lambda a: (a - a.mean(0)) / a.std(0)
    return np.abs(z(rankdata(q, axis=0)).T @ z(rankdata(y)) / len(y)).mean()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--no-intervals', action='store_true'); ap.add_argument('--scores', help='folder with your own scores (from train.py)')
    a = ap.parse_args(); rng = np.random.default_rng(0); point, boot = {}, []
    for db in DB:
        t, S = subjective(db), scores(db, a.scores); y = t.mos.values
        point[db] = [mean_srocc(S[m], y) for m in METHODS]
        if not a.no_intervals:
            G = reference_groups(t.refname); B = []
            for _ in range(1000):
                i = np.concatenate([G[k] for k in rng.integers(0, len(G), len(G))]); B.append([mean_srocc(S[m][i], y[i]) for m in METHODS])
            boot.append(rankdata(-np.array(B), axis=1)); print('  resampled', db, flush=True)
    T = pd.DataFrame(point, index=pd.Index(METHODS, name='method')).rank(ascending=False, method='min').astype(int)
    T['mean_rank'] = T.mean(axis=1); T.insert(0, 'final_rank', T.mean_rank.rank(method='min').astype(int))
    if boot:
        T['low'], T['high'] = np.percentile(np.mean(boot, axis=0), [2.5, 97.5], axis=0)
    T = T.sort_values('mean_rank', kind='stable'); T.to_csv(f'{RESULTS}/table3_ranking.csv')
    print('\nTable 3'); print(T.round(2).to_string()); print('\nSaved in', RESULTS)
