"""Paths, names and loaders shared by the scripts."""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DATA, RESULTS = os.path.join(ROOT, 'data'), os.path.join(ROOT, 'results')
os.makedirs(RESULTS, exist_ok=True)

TRAIN = 'KADID-10k'
TESTS = ['LIVE', 'CSIQ', 'TID2013', 'PieAPP', 'PIPAL']
SIZE = {'KADID-10k': 10125, 'LIVE': 779, 'CSIQ': 866, 'TID2013': 3000, 'PieAPP': 600, 'PIPAL': 23200}
SEEDS = [f'seed{i}' for i in range(5)]
CLASSICAL = ['PSNR', 'SSIM', 'MS-SSIM', 'VIF', 'FSIMc', 'MAD', 'GMSD', 'VSI', 'NLPD']
LEARNED = ['WaDIQaM-FR', 'PieAPP', 'LPIPS-VGG', 'DISTS', 'AHIQ']
PROPOSED = ['APR-LHSQI v1', 'APR-LHSQI v2', 'APR-LHSQI v3']


def subjective(db):
    """name, refname and mos (MOS or DMOS as published) of one database"""
    path = os.path.join(DATA, 'subjective_scores', f'{db}.csv')
    if not os.path.exists(path):
        sys.exit(f'{path} is missing. Create it from your own copy of the database:\n'
                 f'    python scripts/prepare_subjective_scores.py {db} <folder of the database>')
    return pd.read_csv(path)


def scores(db, scores_dir=None):
    """dictionary: method -> array of shape (images, training seeds), in the order of subjective(db)"""
    names = subjective(db).name
    other = pd.read_csv(os.path.join(DATA, 'scores', f'other_metrics_{db}.csv')).set_index('name').loc[names]
    out = {m: other[[m]].values.astype(float) for m in other}
    for v in ('v1', 'v2', 'v3'):
        t = pd.read_csv(os.path.join(scores_dir or os.path.join(DATA, 'scores'), f'apr_lhsqi_{v}_{db}.csv')).set_index('name').loc[names]
        out[f'APR-LHSQI {v}'] = t[[c for c in t if c.startswith('seed')]].values.astype(float)
    return out


def features(db, deep=False):
    """raw features (with name, refname, mos and MSE) of one database, in the order of subjective(db)"""
    t = subjective(db)
    for kind in ('handcrafted', 'deep')[:1 + deep]:
        t = t.merge(pd.read_csv(os.path.join(DATA, 'features', f'{kind}_{db}.csv.gz')), on='name', validate='1:1')
    if len(t) != SIZE[db]:
        raise ValueError(f'{db}: {len(t)} images found, {SIZE[db]} expected')
    return t


def reference_groups(refname):
    r = np.asarray(refname)
    return [np.where(r == u)[0] for u in np.unique(r)]
