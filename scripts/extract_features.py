"""Compute the saved features again from the images (hours for the large databases).

    python scripts/extract_features.py CSIQ /data/CSIQ --deep --device cuda [--limit 20] [--check]

Handcrafted features run on all CPU cores; --deep adds the VGG-16 features of v3. --check compares the result with the
features in data/features. Files are written to the folder `output`.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from common import DATA, ROOT, SIZE
from apr_lhsqi.datasets import load
from apr_lhsqi.features_extended import DEEP_NAMES, EXTENDED_NAMES, SUPPLEMENT_NAMES, extract_extended_features, extract_supplement
from apr_lhsqi.imageio import load_pair


def handcrafted(pair):
    r, d = load_pair(*pair)
    return [float(np.mean((r - d) ** 2)), *extract_extended_features(r, d), *extract_supplement(r, d)]


def save(rows, names, columns, kind, a):
    t = pd.DataFrame(rows, columns=columns); t.insert(0, 'name', names); path = os.path.join(a.out, f'{kind}_{a.database}.csv.gz'); t.to_csv(path, index=False); print('saved', path)
    if a.check:
        s = pd.read_csv(f'{DATA}/features/{kind}_{a.database}.csv.gz').set_index('name').loc[names]
        print(f'  largest difference from the saved {kind} features: {np.abs(s[columns].values - t[columns].values).max():.1e}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('database', choices=list(SIZE)); ap.add_argument('folder'); ap.add_argument('--deep', action='store_true'); ap.add_argument('--device', default='cpu')
    ap.add_argument('--limit', type=int); ap.add_argument('--check', action='store_true'); ap.add_argument('--out', default=os.path.join(ROOT, 'output')); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    p = load(a.database, a.folder); p = p.head(a.limit) if a.limit else p; pairs, names, rows = list(zip(p.ref, p.dist)), list(p.name), []
    with ProcessPoolExecutor() as pool:
        for i, r in enumerate(pool.map(handcrafted, pairs, chunksize=4), 1):
            rows.append(r)
            if i % 100 == 0 or i == len(pairs): print(f'handcrafted {i}/{len(pairs)}', flush=True)
    save(rows, names, ['MSE', *EXTENDED_NAMES, *SUPPLEMENT_NAMES], 'handcrafted', a)
    if a.deep:
        from apr_lhsqi.deep import DeepFeatures
        f = DeepFeatures(a.device); save([f(*load_pair(*q)) for q in pairs], names, list(DEEP_NAMES), 'deep', a)
