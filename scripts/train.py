"""Train APR-LHSQI on KADID-10k from the saved features and score the five test databases.

    python scripts/train.py v3                 # one version, five seeds
    python scripts/train.py v1 v2 v3 ablation  # everything in Tables 2 and 4
    python scripts/train.py v3 --seeds 1       # quick check with the first seed
    python scripts/train.py v2 --select        # choose the settings again by five-fold cross-validation

Models and scores are written to the folder `output`. `ablation` is v2 without the monotonic constraints and with the
scoring rule of v1.
"""
import argparse
import os

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from common import ROOT, TESTS, TRAIN, features
from apr_lhsqi.features import FEATURE_NAMES
from apr_lhsqi.features_extended import SPEC_V2, SPEC_V3, feature_vector, spec_arrays
from apr_lhsqi.metric import identity_output, score_v1, score_v2
from apr_lhsqi.model import TreeEnsemble
from apr_lhsqi.stats import srocc

V1 = dict(depth=8, learning_rate=.05, iterations=700)
V2 = dict(depth=8, learning_rate=.05, l2_leaf_reg=3, iterations=1000)          # chosen by cross-validation inside KADID-10k
GRID = [dict(V2, depth=6), V2, dict(depth=8, learning_rate=.03, l2_leaf_reg=10, iterations=1500)]


def load(db, version):
    """feature matrix, mean squared error, and the table with name, refname and mos"""
    t = features(db, deep=version == 'v3')
    X = t[list(FEATURE_NAMES)].values if version == 'v1' else feature_vector(t, t, t.MSE.values, t if version == 'v3' else None)
    return X, t.MSE.values, t[['name', 'refname', 'mos']]


def fit(X, t, version, seed, settings):
    y = (t.mos.values - 1) / 4                                    # KADID-10k scores 1..5 -> 0..1
    extra = {}
    if version in ('v2', 'v3'):
        _, directions, ideal = spec_arrays(SPEC_V3 if version == 'v3' else SPEC_V2); n = t.refname.nunique()
        X, y = np.vstack([X, np.tile(ideal, (n, 1))]), np.r_[y, np.ones(n)]      # one identical pair per reference image, target 1
        extra['monotone_constraints'] = [int(d) for d in directions]
    return CatBoostRegressor(loss_function='RMSE', random_seed=seed, verbose=0, allow_writing_files=False, **settings, **extra).fit(X, y)


def score(model, X, mse, version):
    return score_v2(model.predict(X), identity_output(model.predict, version), mse) if version in ('v2', 'v3') else score_v1(model.predict(X), mse)


def select(version, X, mse, t):
    """five-fold cross-validation with separate reference images; criterion: mean SROCC of the folds"""
    from sklearn.model_selection import GroupKFold
    for s in GRID:
        r = [srocc(score(fit(X[a], t.iloc[a], version, 0, s), X[b], mse[b], version), t.mos.values[b]) for a, b in GroupKFold(5).split(X, groups=t.refname)]
        print(f'  {version} {s}: SROCC {np.mean(r):.4f} (sd {np.std(r):.4f})', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('versions', nargs='+', choices=['v1', 'v2', 'v3', 'ablation']); ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--select', action='store_true'); ap.add_argument('--iterations', type=int, help='fewer trees, for a quick test of the script')
    ap.add_argument('--out', default=os.path.join(ROOT, 'output')); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    for v in a.versions:
        settings = dict(V1 if v == 'v1' else V2)
        if a.iterations:
            settings['iterations'] = a.iterations
            for g in GRID: g['iterations'] = a.iterations
        X, mse, t = load(TRAIN, v)
        if a.select:
            select(v, X, mse, t); continue
        test = {db: load(db, v) for db in TESTS}; out = {db: d[2][['name']].copy() for db, d in test.items()}
        for seed in range(a.seeds):
            m = fit(X, t, v, seed, settings)
            for db, (Z, e, _) in test.items(): out[db][f'seed{seed}'] = score(m, Z, e, v)
            if v != 'ablation':
                names = FEATURE_NAMES if v == 'v1' else spec_arrays(SPEC_V3 if v == 'v3' else SPEC_V2)[0]
                e = TreeEnsemble.from_catboost(m, names, f'APR-LHSQI {v}, trained on KADID-10k, training seed {seed}')
                if np.abs(e.predict(X[:2000]) - m.predict(X[:2000])).max() > 1e-9: raise RuntimeError('the converted model does not reproduce CatBoost')
                if v != 'v1': e.identity_output = identity_output(e.predict, v)
                e.save(os.path.join(a.out, f'APR_LHSQI_paper_{v}_seed{seed}.npz'))
            print(f'{v} seed {seed}: SROCC', {db: round(srocc(out[db][f"seed{seed}"], d[2].mos), 4) for db, d in test.items()}, flush=True)
        for db in TESTS: out[db].to_csv(os.path.join(a.out, f'apr_lhsqi_{v}_{db}.csv'), index=False)
        print(f'{v} mean of {a.seeds} seed(s): SROCC', {db: round(float(np.mean([srocc(out[db][c], d[2].mos) for c in out[db] if c != 'name'])), 4) for db, d in test.items()}, flush=True)
