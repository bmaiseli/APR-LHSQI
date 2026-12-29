"""Tables 7 and 8 of the paper (reliability of v2, v3 and TOPIQ; running time), from the saved scores.

    python scripts/make_reliability_table.py

The scores in data/reliability were made by run_reliability_speed.py with 81 (identical images) and 40 (distorted
images) reference images of KADID-10k.
"""
import numpy as np
import pandas as pd

from common import DATA, RESULTS, SEEDS, features, scores, subjective

M = ['v2', 'v3', 'TOPIQ']


def row(test, case, errors, refs):
    """error rates (%) and the difference v3 - TOPIQ with its 95% interval (resampling of the reference images)"""
    g = errors.groupby(np.asarray(refs)).sum(); n = errors.groupby(np.asarray(refs)).size().values; d = (g.v3 - g.TOPIQ).values; c = []
    for seed in (1, 2, 3):      # three runs of 20,000 resamples; the widest limits are reported
        w = np.random.default_rng(seed).multinomial(len(d), np.ones(len(d)) / len(d), size=20000)
        c.append(np.percentile(100 * (w @ d) / (w @ n), [2.5, 97.5]))
    r = 100 * errors[M].mean()
    return dict(test=test, case=case, cases=len(errors), **r, difference=r.v3 - r.TOPIQ, low=min(x[0] for x in c), high=max(x[1] for x in c))


def severity(db):
    """steps between consecutive severity levels: distortion type and level of every image"""
    t = subjective(db).merge(features(db)[['name', 'MSE']], on='name')
    if db == 'TID2013':
        x = t.name.str.extract(r'^[iI]\d+_(\d+)_(\d+)'); t['type'], t['level'] = x[0], x[1].astype(int)
        keep = ~t.type.isin(['15', '16', '17', '18'])      # their levels are not a simple increase in severity
    elif db == 'CSIQ':
        x = t.name.str.extract(r'\.([^.]+)\.(\d+)\.png$'); t['type'], t['level'] = x[0].str.lower(), x[1].astype(int); keep = t.level > 0
    elif db == 'LIVE':                                      # no level numbers: ordered by the pixel error
        t['type'], t['level'] = t.name.str.split('/').str[1], t.MSE; keep = t.MSE >= 0
    else:                                                   # PIPAL: super-resolution images, ordered by the scale factor
        key = {}
        for group, sizes in {'00': [2, 3, 3, 3, 1], '01': [3, 3, 3, 3, 4]}.items():
            k = 0
            for method, n in enumerate(sizes):
                for level in range(n):
                    key[f'{group}_{k:02d}'] = (f'{group}-{method}', level); k += 1
        code = t.name.str.extract(r'_(\d+_\d+)\.')[0]; keep = code.isin(key)
        t['type'], t['level'] = code.map(lambda v: key.get(v, ('', 0))[0]), code.map(lambda v: key.get(v, ('', 0))[1])
    return t, keep


if __name__ == '__main__':
    R = []
    I = pd.read_csv(f'{DATA}/reliability/identical_images.csv').set_index('ref')
    S = pd.read_csv(f'{DATA}/reliability/severity_scores.csv').sort_values(['ref', 'kind', 'level']).reset_index(drop=True)
    print(f'Identical images ({len(I)} pairs)'); print(pd.DataFrame({'score other than 1 (%)': 100 * (I[M] != 1).mean(), 'lowest': I[M].min(), 'highest': I[M].max()}).round(3).to_string())
    label = {'noise': 'Noise', 'jpeg': 'JPEG compression', 'blur': 'Blur'}
    above = pd.DataFrame({m: S[m] > S.ref.map(I[m]) + 1e-6 for m in M})
    steps = S.groupby(['ref', 'kind'])[M].diff(); first = steps.v3.isna()
    for test, E, keep in (('distorted scored above identical', above, ~S.ref.isna()), ('small severity steps', steps > 1e-6, ~first)):
        for k, name in label.items():
            i = keep & (S.kind == k); R.append(row(test, name, E[i], S.ref[i]))
        R.append(row(test, 'All', E[keep], S.ref[keep]))
    print('\nLargest incorrect rise in score:', steps.max().round(3).to_dict())
    for db in ('LIVE', 'CSIQ', 'TID2013', 'PIPAL'):
        t, keep = severity(db); q = scores(db); cols = []
        for m in ('v2', 'v3'):
            t[[f'{m}_{s}' for s in SEEDS]] = q[f'APR-LHSQI {m}']; cols += [f'{m}_{s}' for s in SEEDS]
        t['TOPIQ'] = q['TOPIQ']; cols.append('TOPIQ'); t = t[keep].sort_values(['refname', 'type', 'level'], kind='stable')
        g = t.groupby(['refname', 'type']); d = g[cols].diff()[g.cumcount() > 0]
        d = d[~(d == 0).all(axis=1)]                             # steps between two identical image files are left out
        e = pd.DataFrame({m: (d[[c for c in cols if c.startswith(m)]] >= 0).mean(axis=1) for m in M})
        R.append(row('unseen databases', db, e, t.refname.loc[d.index]))
    R = pd.DataFrame(R); R.to_csv(f'{RESULTS}/table7_reliability.csv', index=False)
    print('\nError rates (%), and v3 - TOPIQ in percentage points with its 95% interval'); print(R.round(2).to_string(index=False)); print('\nSaved in', RESULTS)
    print('\nTable 8 (running time and memory)'); print(pd.read_csv(f'{DATA}/reliability/speed.csv').round(1).to_string(index=False))
