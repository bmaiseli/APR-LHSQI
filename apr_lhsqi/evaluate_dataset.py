"""Score a whole database.

    python -m apr_lhsqi.evaluate_dataset csiq /data/CSIQ --version v3 --device cuda --out csiq_scores.csv

Use `pairs` as the database name to score your own CSV file with the columns ref, dist and, optionally, mos.
"""
from __future__ import annotations

import argparse

import pandas as pd

from .datasets import READERS, load
from .metric import APRLHSQI, VERSIONS
from .stats import evaluate


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset', choices=sorted(READERS) + ['pairs'])
    ap.add_argument('path', help='folder of the extracted database, or the CSV file for `pairs`')
    ap.add_argument('--version', default='v3', choices=VERSIONS)
    ap.add_argument('--model', help='another model file of the same version')
    ap.add_argument('--device', default='cpu', help="'cpu' or 'cuda' (VGG-16 part of v3)")
    ap.add_argument('--limit', type=int, help='score only the first LIMIT pairs')
    ap.add_argument('--out', default='scores.csv')
    a = ap.parse_args(argv)
    pairs = pd.read_csv(a.path) if a.dataset == 'pairs' else load(a.dataset, a.path)
    pairs = pairs.head(a.limit).copy() if a.limit else pairs
    metric, scores = APRLHSQI(a.version, a.model, a.device), []
    for i, (ref, dist) in enumerate(zip(pairs.ref, pairs.dist), 1):
        scores.append(metric(ref, dist))
        if i % 100 == 0 or i == len(pairs):
            print(f'{i}/{len(pairs)}', flush=True)
    pairs['score'] = scores
    pairs.drop(columns=[c for c in ('ref', 'dist') if a.dataset != 'pairs']).to_csv(a.out, index=False)
    print('saved', a.out)
    if 'mos' in pairs and len(pairs) > 10:
        print('  '.join(f'{k} {v:.4f}' for k, v in evaluate(pairs.score, pairs.mos).items()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
