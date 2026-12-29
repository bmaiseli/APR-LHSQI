"""The 35 features of APR-LHSQI v1 (Sections 2.1-2.7 of the paper), in the order f1 ... f35.

All images are float64 arrays of shape (H, W, 3) with values in [0, 1].
The implementation uses OpenCV primitives with reflected borders (BORDER_REFLECT_101).
"""
from __future__ import annotations

import numpy as np
import cv2

FEATURE_NAMES = (
    'S_mu', 'S_sigma', 'S_rho', 'S_gamma', 'S_kappa', 'mean_reliability',
    'LHSQI_rel_strict', 'LHSQI_rel_renorm', 'LHSQI_equal',
    'Y_mean_sim', 'Y_std_sim', 'mean_shift_sim', 'contrast_sim',
    'grad_sim_mean', 'grad_stability', 'grad_q25', 'grad_q10', 'orientation_sim',
    'edge_grad_sim', 'detail_sim',
    'chroma_sim', 'sat_mean_sim', 'sat_std_sim', 'sat_sim',
    'block_sim', 'grad_sim_scale2', 'grad_sim_scale4',
    'QY_std', 'QY_q05', 'QY_q10', 'QY_q25', 'QRY_std', 'QRY_q05', 'QRY_q10', 'QRY_q25',
)

_BORDER = cv2.BORDER_REFLECT_101
VARIANCE_FLOOR = 1e-6          # local variance below which skew/kurtosis are set to 0
_C_MU, _C_SIGMA, _C_RHO, _C_GAMMA, _C_KAPPA, _EPS = 1e-4, 9e-4, 9e-4, 1e-4, 1e-4, 1e-12


def _gauss(x: np.ndarray) -> np.ndarray:
    """11x11 Gaussian window, sigma 1.5, reflect-101 border."""
    return cv2.GaussianBlur(x, (11, 11), 1.5, borderType=_BORDER)


def _sim(a, b, c):
    return (2.0 * a * b + c) / (a * a + b * b + c)


def _quantile(x: np.ndarray, p: float) -> float:
    return float(np.quantile(x, p))          # linear interpolation


def gray(rgb: np.ndarray) -> np.ndarray:
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def _shape_stats(x: np.ndarray, mx: np.ndarray, floor: float):
    """Local skewness and excess kurtosis, numerically stable in flat regions."""
    c = x.mean()
    d = x - c
    md = mx - c
    e2, e3, e4 = _gauss(d * d), _gauss(d * d * d), _gauss((d * d) * (d * d))
    var = np.maximum(e2 - md * md, 0.0)
    m3 = e3 - 3.0 * md * e2 + 2.0 * md ** 3
    m4 = e4 - 4.0 * md * e3 + 6.0 * md * md * e2 - 3.0 * md ** 4
    ok = var > floor
    skew = np.zeros_like(var)
    kurt = np.zeros_like(var)
    skew[ok] = m3[ok] / var[ok] ** 1.5
    kurt[ok] = m4[ok] / var[ok] ** 2 - 3.0
    return skew, kurt


def lhsqi_maps(x: np.ndarray, y: np.ndarray, floor: float = VARIANCE_FLOOR):
    """Local similarity maps (Sm, Ss, Sr, Sg, Sk), reliability r, and pooled maps Q, QR."""
    mx, my = _gauss(x), _gauss(y)
    vx = np.maximum(_gauss(x * x) - mx * mx, 0.0)
    vy = np.maximum(_gauss(y * y) - my * my, 0.0)
    cov = _gauss(x * y) - mx * my
    gx, kx = _shape_stats(x, mx, floor)
    gy, ky = _shape_stats(y, my, floor)
    sx, sy = np.sqrt(vx), np.sqrt(vy)
    s_mu = (2 * mx * my + _C_MU) / (mx * mx + my * my + _C_MU)
    s_sigma = (2 * sx * sy + _C_SIGMA) / (vx + vy + _C_SIGMA)
    s_rho = (1 + np.clip((2 * cov + _C_RHO) / (vx + vy + _C_RHO), -1, 1)) / 2
    s_gamma = (1 + np.clip((2 * gx * gy + _C_GAMMA) / (gx * gx + gy * gy + _C_GAMMA), -1, 1)) / 2
    s_kappa = (1 + np.clip((2 * kx * ky + _C_KAPPA) / (kx * kx + ky * ky + _C_KAPPA), -1, 1)) / 2
    rel = np.clip(2 * sx * sy / (vx + vy + _EPS), 0, 1)
    q = 0.2 * (s_mu + s_sigma + s_rho + s_gamma + s_kappa)
    qr = 0.2 * (s_mu + s_sigma + s_rho + rel * s_gamma + rel * s_kappa)
    return s_mu, s_sigma, s_rho, s_gamma, s_kappa, rel, q, qr


def _gradient_features(y1: np.ndarray, y2: np.ndarray):
    sob = lambda z, dx, dy: cv2.Sobel(z, cv2.CV_64F, dx, dy, ksize=3, borderType=_BORDER)
    gx1, gy1, gx2, gy2 = sob(y1, 1, 0), sob(y1, 0, 1), sob(y2, 1, 0), sob(y2, 0, 1)
    g1, g2 = np.sqrt(gx1 ** 2 + gy1 ** 2), np.sqrt(gx2 ** 2 + gy2 ** 2)
    gms = (2 * g1 * g2 + 0.0026) / (g1 * g1 + g2 * g2 + 0.0026)
    ori = (1 + np.clip((gx1 * gx2 + gy1 * gy2) / np.maximum(g1 * g2, 1e-6), -1, 1)) / 2
    w = g1 + 1e-4
    edges = g1 >= _quantile(g1, 0.75)
    edge_mean = gms[edges].mean() if edges.any() else gms.mean()
    return [gms.mean(), 1 / (1 + 5 * gms.std()), _quantile(gms, 0.25), _quantile(gms, 0.10),
            float((ori * w).sum() / w.sum()), edge_mean, _sim(g1.mean(), g2.mean(), 1e-6)]


def _saturation(rgb: np.ndarray) -> np.ndarray:
    mx, mn = rgb.max(axis=2), rgb.min(axis=2)
    s = np.zeros_like(mx)
    nz = mx > 0
    s[nz] = (mx[nz] - mn[nz]) / mx[nz]
    return s


def _block_vector(y: np.ndarray) -> np.ndarray:
    h, w = y.shape
    kc, kr = np.arange(8, w, 8), np.arange(8, h, 8)
    z = np.concatenate([np.abs(y[:, kc] - y[:, kc - 1]).T.ravel(),
                        np.abs(y[kr, :] - y[kr - 1, :]).ravel()])
    return z if z.size else np.zeros(1)


def _block_mean_matrix(n: int, m: int, factor: int) -> np.ndarray:
    w = np.zeros((m, n))
    for i in range(m):
        a, b = i * factor, min((i + 1) * factor, n)
        if a >= n:                       # output row beyond the input: repeat the last sample
            a, b = n - 1, n
        w[i, a:b] = 1.0 / (b - a)
    return w


def _area_down(x: np.ndarray, scale: float) -> np.ndarray:
    """Block-average downsampling by 1/scale (identical to OpenCV INTER_AREA for these scales)."""
    factor = int(round(1.0 / scale))
    h, w = x.shape
    oh, ow = max(1, int(np.rint(h * scale))), max(1, int(np.rint(w * scale)))
    return _block_mean_matrix(h, oh, factor) @ x @ _block_mean_matrix(w, ow, factor).T


def extract_features(ref: np.ndarray, dist: np.ndarray, variance_floor: float = VARIANCE_FLOOR) -> np.ndarray:
    """Return the 35-element feature vector of v1 (order = FEATURE_NAMES)."""
    if ref.shape != dist.shape or ref.ndim != 3 or ref.shape[2] != 3:
        raise ValueError(f'expected two HxWx3 arrays of equal shape, got {ref.shape} and {dist.shape}')
    ref = np.ascontiguousarray(ref, dtype=np.float64)
    dist = np.ascontiguousarray(dist, dtype=np.float64)
    y1, y2 = gray(ref), gray(dist)

    terms = np.zeros((6, 3))
    equal, strict, renorm = np.zeros(3), np.zeros(3), np.zeros(3)
    for c in range(3):
        sm, ss, sr, sg, sk, r, q, qr = lhsqi_maps(np.ascontiguousarray(ref[..., c]),
                                                  np.ascontiguousarray(dist[..., c]), variance_floor)
        for j, m in enumerate((sm, ss, sr, sg, sk, r)):
            terms[j, c] = m.mean()
        equal[c], strict[c] = q.mean(), qr.mean()
        renorm[c] = ((0.2 * (sm + ss + sr) + 0.2 * r * (sg + sk)) / np.maximum(0.6 + 0.4 * r, 1e-12)).mean()
    f = list(terms.mean(axis=1)) + [strict.mean(), renorm.mean(), equal.mean()]

    m1, m2, s1, s2 = y1.mean(), y2.mean(), y1.std(), y2.std()
    f += [_sim(m1, m2, 1e-4), _sim(s1, s2, 9e-4), 1 / (1 + 12 * abs(m1 - m2)),
          1 / (1 + 3 * abs(np.log((s2 + 1e-5) / (s1 + 1e-5))))]
    f += _gradient_features(y1, y2)

    cb1, cb2 = 0.564 * (ref[..., 2] - y1), 0.564 * (dist[..., 2] - y2)
    cr1, cr2 = 0.713 * (ref[..., 0] - y1), 0.713 * (dist[..., 0] - y2)
    sa, sb = _saturation(ref), _saturation(dist)
    f += [1 / (1 + 80 * ((cb1 - cb2) ** 2 + (cr1 - cr2) ** 2).mean()),
          _sim(sa.mean(), sb.mean(), 1e-4), _sim(sa.std(), sb.std(), 1e-4),
          1 / (1 + 8 * np.abs(sa - sb).mean())]

    a, b = _block_vector(y1), _block_vector(y2)
    f.append(np.sqrt(_sim(a.mean(), b.mean(), 1e-5) * _sim(a.std(), b.std(), 1e-5))
             / (1 + 6 * np.abs(a - b).mean()))
    f.append(_gradient_features(_area_down(y1, 0.5), _area_down(y2, 0.5))[0])
    f.append(_gradient_features(_area_down(y1, 0.25), _area_down(y2, 0.25))[0])

    *_, q, qr = lhsqi_maps(y1, y2, variance_floor)
    f += [q.std(), _quantile(q, 0.05), _quantile(q, 0.10), _quantile(q, 0.25),
          qr.std(), _quantile(qr, 0.05), _quantile(qr, 0.10), _quantile(qr, 0.25)]
    out = np.asarray(f, dtype=np.float64)
    if not np.all(np.isfinite(out)):
        bad = [n for n, v in zip(FEATURE_NAMES, out) if not np.isfinite(v)]
        raise FloatingPointError(f'non-finite feature(s): {", ".join(bad)}')
    return out
