"""Train the models behind Table 5 and Figure 3 of the paper: APR-LHSQI with one component altered.

    python scripts/train_components.py               # all models (about 2.5 h on 2 CPU cores)
    python scripts/train_components.py --seeds 1     # first seed only

The upper part of the table alters v2 (five seeds) and the lower part v3 (three seeds). Results are written to
output/ablation; to build the table from them, use:  python scripts/make_components_table.py --data output/ablation
"""
import argparse
import os

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from common import ROOT, TESTS, TRAIN
from groups import GROUPS, slug
from train import V2, load
from apr_lhsqi.features_extended import SPEC_V3, spec_arrays
from apr_lhsqi.metric import score_v1, score_v2

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seeds', type=int, default=5, help='at most this many seeds (v3 models use up to three)')
    ap.add_argument('--iterations', type=int, help='fewer trees, for a quick test of the script')
    ap.add_argument('--out', default=os.path.join(ROOT, 'output', 'ablation')); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    names, directions, ideal = spec_arrays(SPEC_V3); names = [str(n) for n in names]; directions, ideal = np.asarray(directions), np.asarray(ideal)
    X, _, t = load(TRAIN, 'v3'); y = (t.mos.values - 1) / 4; n_ref = t.refname.nunique()
    test = {db: load(db, 'v3') for db in TESTS}; settings = dict(V2, **({'iterations': a.iterations} if a.iterations else {}))

    def fit(ix, seed, constraints=True, identity_rows=True):
        A, b = X[:, ix], y
        if identity_rows:
            A, b = np.vstack([A, np.tile(ideal[ix], (n_ref, 1))]), np.r_[y, np.ones(n_ref)]
        extra = dict(monotone_constraints=[int(d) for d in directions[ix]]) if constraints else {}
        return CatBoostRegressor(loss_function='RMSE', random_seed=seed, verbose=0, allow_writing_files=False, **settings, **extra).fit(A, b)

    def score(m, ix, rule):
        z = float(m.predict(ideal[ix][None])[0])
        return {db: score_v2(m.predict(Z[:, ix]), z, e) if rule == 'v2' else score_v1(m.predict(Z[:, ix]), e) for db, (Z, e, _) in test.items()}

    every = np.arange(len(names)); v2 = np.array([i for i, n in enumerate(names) if n not in GROUPS['Deep (VGG-16)']])
    out, importance = {}, {}

    def add(name, q):
        for db in TESTS: out.setdefault(f'{name}|{db}', []).append(q[db])
        print(' ', name, 'seed', len(out[f'{name}|{TESTS[0]}']) - 1, flush=True)

    for seed in range(min(a.seeds, 5)):
        add('v2_scoring_rule_v1', score(fit(v2, seed), v2, 'v1'))
        add('v2_no_identity_rows', score(fit(v2, seed, identity_rows=False), v2, 'v2'))
        add('v2_no_constraints', score(fit(v2, seed, constraints=False), v2, 'v2'))
        add('v2_ablation', score(fit(v2, seed, constraints=False, identity_rows=False), v2, 'v1'))
    for seed in range(min(a.seeds, 3)):
        importance[f'seed{seed}'] = fit(every, seed).get_feature_importance()
        for g, members in GROUPS.items():
            if g != 'Deep (VGG-16)':                                                   # v3 without the deep features is v2
                ix = np.array([i for i, n in enumerate(names) if n not in members]); add('v3_without_' + slug(g), score(fit(ix, seed), ix, 'v2'))
        ix = np.array([names.index(n) for n in GROUPS['Existing metrics']]); add('existing_metrics_only', score(fit(ix, seed), ix, 'v2'))
    np.savez_compressed(os.path.join(a.out, 'component_scores.npz'), **{k: np.stack(v, 1) for k, v in out.items()})
    pd.DataFrame({'feature': names, **importance}).to_csv(os.path.join(a.out, 'feature_importance_v3.csv'), index=False, float_format='%.6f')
    print('Saved in', a.out)
