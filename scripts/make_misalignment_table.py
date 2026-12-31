"""Table 9 of the paper: sensitivity to small shifts and rotations, from the saved scores.

    python scripts/make_misalignment_table.py

The values are the percentages of the 81 reference images of KADID-10k whose misaligned copy was scored worse than the JPEG
copy (quality factor 20) of the same image. All copies were cropped by 32 pixels on each side before scoring.
"""
import os

import pandas as pd

from common import DATA, RESULTS

METHODS = ['SSIM', 'FSIMc', 'GMSD', 'LPIPS-VGG', 'DISTS', 'TOPIQ', 'APR-LHSQI v2', 'APR-LHSQI v3']
CASES = ['shift 1', 'shift 2', 'shift 4', 'rotate 0.5', 'rotate 1', 'rotate 2']
LOWER_IS_BETTER = {'GMSD', 'LPIPS-VGG', 'DISTS'}

if __name__ == '__main__':
    d = pd.read_csv(os.path.join(DATA, 'scores', 'misalignment_KADID-10k.csv')); T = {}
    for m in METHODS:
        w = d.pivot(index='ref', columns='case', values=m) * (-1 if m in LOWER_IS_BETTER else 1)
        T[m] = [100 * (w[c] < w['JPEG 20']).mean() for c in CASES]
    T = pd.DataFrame(T, index=CASES).T.rename_axis('method'); T.to_csv(f'{RESULTS}/table9_misalignment.csv')
    print('Table 9 (%)'); print(T.round(1).to_string()); print('\nSaved in', RESULTS)
