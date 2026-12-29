"""Performance criteria of the paper: SROCC, KROCC, and PLCC after the five-parameter logistic mapping.

The logistic fit has several local optima. It is therefore started from the best points of a grid over the slope and
the centre; the other three parameters are linear and are solved exactly at every step.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import kendalltau, pearsonr, spearmanr


def srocc(q, y) -> float:
    return float(abs(spearmanr(q, y)[0]))


def krocc(q, y) -> float:
    return float(abs(kendalltau(q, y)[0]))


def plcc(q, y) -> float:
    """PLCC between y and a1 (1/2 - 1 / (1 + exp(a2 (q - a3)))) + a4 q + a5, fitted by least squares."""
    x, y = np.asarray(q, float), np.asarray(y, float)
    x, y, n = (x - x.mean()) / x.std(), y - y.mean(), len(x)
    part = np.argsort(x)[::max(1, n // 3000)] if n > 4000 else np.arange(n)      # the grid uses at most ~3000 points

    def fitted(b, c, xs, ys):
        m = np.column_stack([.5 - 1 / (1 + np.exp(np.clip(b * (xs - c), -500, 500))), xs, np.ones(len(xs))])
        return m @ np.linalg.lstsq(m, ys, rcond=None)[0]

    lo, hi = x.min(), x.max()
    centres = np.unique(np.r_[np.linspace(lo - 3, hi + 3, 30), np.quantile(x, np.linspace(.01, .99, 25))])
    grid = sorted((((y[part] - fitted(b, c, x[part], y[part])) ** 2).sum(), b, c)
                  for b in np.geomspace(.03, 100, 34) for c in centres)
    starts = []
    for g in grid[:200]:
        if all(abs(np.log(g[1] / s[1])) > .5 or abs(g[2] - s[2]) > .4 for s in starts):
            starts.append(g)
        if len(starts) == 6:
            break
    best = -1.0
    for _, b, c in starts:
        r = least_squares(lambda t: y - fitted(np.exp(t[0]), t[1], x, y), [np.log(b), c], max_nfev=200,
                          bounds=([np.log(.001), lo - 60], [np.log(200), hi + 60]))
        best = max(best, pearsonr(fitted(np.exp(r.x[0]), r.x[1], x, y), y)[0], pearsonr(fitted(b, c, x, y), y)[0])
    return float(best)


def evaluate(q, y) -> dict:
    """SROCC, KROCC and PLCC (absolute values) between objective scores q and subjective scores y."""
    return {'SROCC': srocc(q, y), 'KROCC': krocc(q, y), 'PLCC': plcc(q, y)}
