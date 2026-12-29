"""Write data/subjective_scores/<database>.csv (name, refname, mos) from your own copy of a database.

    python scripts/prepare_subjective_scores.py CSIQ /data/CSIQ
"""
import argparse
import os

from common import DATA, SIZE
from apr_lhsqi.datasets import load

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('database', choices=list(SIZE)); ap.add_argument('folder'); a = ap.parse_args()
    p = load(a.database, a.folder)
    if len(p) != SIZE[a.database]:
        raise SystemExit(f'{len(p)} images found, {SIZE[a.database]} expected')
    os.makedirs(f'{DATA}/subjective_scores', exist_ok=True)
    p[['name', 'refname', 'mos']].to_csv(f'{DATA}/subjective_scores/{a.database}.csv', index=False); print('saved', a.database, len(p), 'images')
