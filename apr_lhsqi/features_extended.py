"""The handcrafted features added in APR-LHSQI v2 and v3 (Section 2.8 of the paper).

extract_extended_features   66 raw values: the 35 features of v1 and 31 new ones
extract_supplement          2 more values: masked orientation similarity and the largest block errors
feature_vector              the final vector: 68 features for v2, 88 for v3 (with the VGG-16 features of deep.py)

All inputs are float64 HxWx3 arrays in [0,1].
"""
from __future__ import annotations

import cv2
import numpy as np

from .features import FEATURE_NAMES, VARIANCE_FLOOR, extract_features, gray, lhsqi_maps

_COMP = ('Sm', 'Ss', 'Sr', 'Sg', 'Sk', 'rel')
EXTRA_NAMES = (
    tuple(f'{c}_s{s}' for s in (2, 4) for c in _COMP)
    + ('Sr_std', 'Sr_q05', 'Ss_std', 'Ss_q05', 'Q_worst10_blocks')
    + ('MS_SSIM', 'FSIM_C', 'VIF_pixel', 'GMSD_s1', 'GMSD_s2')
    + tuple(f'band{b}_logratio' for b in range(6))
    + ('dE_mean', 'dE_q95', 'chroma_ratio')
)
EXTENDED_NAMES = tuple(FEATURE_NAMES) + EXTRA_NAMES
_B = cv2.BORDER_REFLECT_101


# ----------------------------------------------------------------------------- helpers
def _area(x, f):
    """Block-average downsampling by an integer factor (OpenCV INTER_AREA)."""
    h, w = x.shape
    return cv2.resize(x, (max(1, int(np.rint(w / f))), max(1, int(np.rint(h / f)))), interpolation=cv2.INTER_AREA)


def _y255(rgb):
    return np.round(gray(rgb) * 255.0)


def _gauss_win(n, s):
    m = (n - 1) / 2
    yy, xx = np.mgrid[-m:m + 1, -m:m + 1]
    h = np.exp(-(xx * xx + yy * yy) / (2 * s * s))
    h[h < np.finfo(float).eps * h.max()] = 0
    return h / h.sum()


def _valid(x, k):
    """'valid' correlation with kernel k (OpenCV filter2D, then crop)."""
    out = cv2.filter2D(x, cv2.CV_64F, k, borderType=cv2.BORDER_CONSTANT)
    ph, pw = k.shape[0] // 2, k.shape[1] // 2
    return out[ph:x.shape[0] - ph, pw:x.shape[1] - pw] if x.shape[0] > 2 * ph and x.shape[1] > 2 * pw else out


_W11 = _gauss_win(11, 1.5)


def _ssim_cs(X, Y, L=255.0):
    C1, C2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    m1, m2 = _valid(X, _W11), _valid(Y, _W11)
    s11 = _valid(X * X, _W11) - m1 ** 2
    s22 = _valid(Y * Y, _W11) - m2 ** 2
    s12 = _valid(X * Y, _W11) - m1 * m2
    cs = np.maximum((2 * s12 + C2) / (s11 + s22 + C2), 0)
    return float((((2 * m1 * m2 + C1) / (m1 ** 2 + m2 ** 2 + C1)) * cs).mean()), float(cs.mean())


def ms_ssim(ref, dist):
    w = np.array([0.0448, 0.2856, 0.3001, 0.2363, 0.1333])
    X, Y = _y255(ref), _y255(dist)
    mcs, s = [], 1.0
    for level in range(5):
        if min(X.shape) < 11:
            w = w[:level] / w[:level].sum() if level else np.array([1.0])
            break
        s, cs = _ssim_cs(X, Y)
        mcs.append(cs)
        X, Y = _area(X, 2), _area(Y, 2)
    vals = np.array(mcs[:-1] + [s]) if mcs else np.array([s])
    w = w[:len(vals)]
    return float(np.prod(np.maximum(vals, 0) ** w))


def gmsd(ref, dist, scale=1):
    X, Y = _y255(ref), _y255(dist)
    k = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]]) / 3.0
    def gm(z):
        z = _area(z, 2 * scale)
        gx = cv2.filter2D(z, cv2.CV_64F, k, borderType=cv2.BORDER_CONSTANT)
        gy = cv2.filter2D(z, cv2.CV_64F, k.T, borderType=cv2.BORDER_CONSTANT)
        return np.sqrt(gx ** 2 + gy ** 2 + 1e-12)
    g1, g2 = gm(X), gm(Y)
    q = (2 * g1 * g2 + 170) / (g1 ** 2 + g2 ** 2 + 170)
    return float(q.std(ddof=1)) if q.size > 1 else 0.0


def vif_pixel(ref, dist):
    """Pixel-domain VIF (Sheikh & Bovik, vifp_mscale)."""
    r, d = _y255(ref), _y255(dist)
    num = den = 0.0
    for scale in range(1, 5):
        n = 2 ** (4 - scale + 1) + 1
        win = _gauss_win(n, n / 5.0)
        if scale > 1:
            if min(r.shape) < 2 * n:
                break
            r, d = _valid(r, win)[::2, ::2], _valid(d, win)[::2, ::2]
        if min(r.shape) < n:
            break
        mu1, mu2 = _valid(r, win), _valid(d, win)
        s1 = np.maximum(_valid(r * r, win) - mu1 ** 2, 0)
        s2 = np.maximum(_valid(d * d, win) - mu2 ** 2, 0)
        s12 = _valid(r * d, win) - mu1 * mu2
        g = s12 / (s1 + 1e-10)
        sv = s2 - g * s12
        low1 = s1 < 1e-10
        g[low1] = 0; sv[low1] = s2[low1]; s1[low1] = 0
        low2 = s2 < 1e-10
        g[low2] = 0; sv[low2] = 0
        neg = g < 0
        sv[neg] = s2[neg]; g[neg] = 0
        sv = np.maximum(sv, 1e-10)
        num += np.sum(np.log10(1 + g ** 2 * s1 / (sv + 2.0)))
        den += np.sum(np.log10(1 + s1 / 2.0))
    return float(num / den) if den > 0 else 1.0


# FSIM-C (port of pyiqa fsim_arch, verified against pyiqa calibration values) -----------
def _meshgrid(H, W):
    x = (np.arange(-(H - 1) / 2, H / 2) / (H - 1)) if H % 2 else (np.arange(-H / 2, H / 2) / H)
    y = (np.arange(-(W - 1) / 2, W / 2) / (W - 1)) if W % 2 else (np.arange(-W / 2, W / 2) / W)
    return np.meshgrid(x, y, indexing='ij')


def _ifftshift(x):
    return np.roll(x, [-(s // 2) for s in x.shape], axis=tuple(range(x.ndim)))


def _logGabor(H, W, scales=4, ori=4, min_len=6, mult=2, sigma_f=0.55, dtheta=1.2):
    gx, gy = _meshgrid(H, W)
    radius = _ifftshift(np.sqrt(gx ** 2 + gy ** 2)); theta = _ifftshift(np.arctan2(-gy, gx))
    radius[0, 0] = 1
    st, ct = np.sin(theta), np.cos(theta)
    lp = _ifftshift(1.0 / (1.0 + (np.sqrt(gx ** 2 + gy ** 2) / 0.45) ** 30))
    lg = []
    for s in range(scales):
        g = np.exp(-(np.log(radius * (min_len * mult ** s)) ** 2) / (2 * np.log(sigma_f) ** 2)) * lp
        g[0, 0] = 0
        lg.append(g)
    tsig = np.pi / (ori * dtheta)
    spread = []
    for o in range(ori):
        a = o * np.pi / ori
        ds, dc = st * np.cos(a) - ct * np.sin(a), ct * np.cos(a) + st * np.sin(a)
        spread.append(np.exp(-(np.abs(np.arctan2(ds, dc)) ** 2) / (2 * tsig ** 2)))
    return np.stack([spread[o] * lg[s] for o in range(ori) for s in range(scales)])


def _phase_congruency(x, F, scales=4, ori=4, k=2.0):
    eps = np.finfo(np.float32).eps
    H, W = x.shape
    eo = np.fft.ifft2(np.fft.fft2(x)[None] * F).reshape(ori, scales, H, W)
    ev, od = eo.real, eo.imag
    an = np.sqrt(ev ** 2 + od ** 2)
    se, so = ev.sum(1, keepdims=True), od.sum(1, keepdims=True)
    xe = np.sqrt(se ** 2 + so ** 2) + eps
    me, mo = se / xe, so / xe
    energy = (ev * me + od * mo - np.abs(ev * mo - od * me)).sum(1)
    a0 = np.sort(an[:, 0].reshape(ori, -1) ** 2, axis=1)
    med = a0[:, (a0.shape[1] - 1) // 2]
    noise_power = (-med / np.log(0.5)) / (F.reshape(ori, scales, H, W)[:, 0] ** 2).sum((-2, -1))
    fi = np.fft.ifft2(F).real.reshape(ori, scales, H, W) * np.sqrt(H * W)
    sum_an2 = (fi ** 2).sum(1).sum((-2, -1))
    sum_aiaj = sum((fi[:, s:s + 1] * fi[:, s + 1:]).sum(1).sum((-2, -1)) for s in range(scales - 1))
    tau = np.sqrt((2 * noise_power * sum_an2 + 4 * noise_power * sum_aiaj) / 2)
    T = (tau * np.sqrt(np.pi / 2) + k * np.sqrt((2 - np.pi / 2) * tau ** 2)) / 1.7
    return (np.maximum(energy - T[:, None, None], 0).sum(0) + eps) / (an.sum((0, 1)) + eps)


def fsim_c(ref, dist):
    x, y = dist * 255.0, ref * 255.0
    ks = max(1, round(min(x.shape[:2]) / 256))
    if ks > 1:
        x, y = (np.stack([_area(z[..., c], ks) for c in range(3)], -1) for z in (x, y))
    M = np.array([[0.299, 0.587, 0.114], [0.5959, -0.2746, -0.3213], [0.2115, -0.5227, 0.3112]])
    xy, yy = x @ M.T, y @ M.T
    F = _logGabor(*xy.shape[:2])
    pcx, pcy = _phase_congruency(xy[..., 0], F), _phase_congruency(yy[..., 0], F)
    sch = np.array([[-3.0, 0, 3], [-10, 0, 10], [-3, 0, 3]]) / 16
    def grad(z):
        gx = cv2.filter2D(z, cv2.CV_64F, sch, borderType=cv2.BORDER_CONSTANT)
        gy = cv2.filter2D(z, cv2.CV_64F, sch.T, borderType=cv2.BORDER_CONSTANT)
        return np.sqrt(np.maximum(gx ** 2 + gy ** 2, 1e-12))
    sim = lambda a, b, c: (2 * a * b + c) / (a ** 2 + b ** 2 + c + 1e-12)
    pm = np.maximum(pcx, pcy)
    s = sim(grad(xy[..., 0]), grad(yy[..., 0]), 160) * sim(pcx, pcy, 0.85) * pm
    s = s * np.abs(sim(xy[..., 1], yy[..., 1], 200) * sim(xy[..., 2], yy[..., 2], 200)) ** 0.03
    return float(s.sum() / pm.sum())


def _band_logratios(y1, y2, nb=6):
    """log10 of (distorted / reference) power in 6 log-spaced radial frequency bands."""
    h, w = y1.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    P1 = np.abs(np.fft.fft2((y1 - y1.mean()) * win)) ** 2
    P2 = np.abs(np.fft.fft2((y2 - y2.mean()) * win)) ** 2
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
    rad = np.sqrt(fx ** 2 + fy ** 2)
    edges = np.geomspace(1.0 / max(h, w), 0.5 * np.sqrt(2), nb + 1)
    out = []
    for b in range(nb):
        m = (rad >= edges[b]) & (rad < edges[b + 1])
        out.append(float(np.log10((P2[m].sum() + 1e-6) / (P1[m].sum() + 1e-6))) if m.any() else 0.0)
    return out


def _lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2Lab).astype(np.float64)


# ----------------------------------------------------------------------------- main
def extract_extended_features(ref, dist, variance_floor=VARIANCE_FLOOR):
    """66 features: the 35 features of v1 followed by EXTRA_NAMES (order = EXTENDED_NAMES)."""
    base = extract_features(ref, dist, variance_floor)
    y1, y2 = gray(ref), gray(dist)
    f = []
    for s in (2, 4):
        a, b = _area(y1, s), _area(y2, s)
        maps = lhsqi_maps(a, b, variance_floor)[:6]
        f += [float(m.mean()) for m in maps]
    sm, ss, sr, sg, sk, rel, q, qr = lhsqi_maps(y1, y2, variance_floor)
    blocks = _area(q, 16) if min(q.shape) >= 16 else q
    worst = np.sort(blocks.ravel())[:max(1, int(np.ceil(0.1 * blocks.size)))].mean()
    f += [float(sr.std()), float(np.quantile(sr, 0.05)), float(ss.std()), float(np.quantile(ss, 0.05)), float(worst)]
    f += [ms_ssim(ref, dist), fsim_c(ref, dist), vif_pixel(ref, dist), gmsd(ref, dist, 1), gmsd(ref, dist, 2)]
    f += _band_logratios(y1, y2)
    L1, L2 = _lab(ref), _lab(dist)
    dE = np.sqrt(((L1 - L2) ** 2).sum(-1))
    c1, c2 = np.hypot(L1[..., 1], L1[..., 2]).mean(), np.hypot(L2[..., 1], L2[..., 2]).mean()
    f += [float(dE.mean()), float(np.quantile(dE, 0.95)), float((c2 + 1.0) / (c1 + 1.0))]
    out = np.concatenate([base, np.asarray(f, dtype=np.float64)])
    if not np.all(np.isfinite(out)):
        bad = [n for n, v in zip(EXTENDED_NAMES, out) if not np.isfinite(v)]
        raise FloatingPointError(f'non-finite feature(s): {", ".join(bad)}')
    return out


# =============================================================================
# Feature vector of v2 and v3: every feature has a fixed ideal value for identical images
# =============================================================================
# v1 features that are NOT ideal when an image is compared with itself (the reliability
# weight r is 0 in flat regions, so QR = 0.6 there even for identical images). Removed in v2 and v3.
DROPPED = ('mean_reliability', 'LHSQI_rel_strict', 'QRY_std', 'QRY_q05', 'QRY_q10', 'QRY_q25', 'rel_s2', 'rel_s4')
SUPPLEMENT_NAMES = ('orientation_sim_masked', 'log_blockMSE_q99')
DEEP_NAMES = tuple(f'vgg{s}_{k}' for s in range(1, 6) for k in ('texture', 'structure', 'l2', 'l2_q95'))
_TWO_SIDED = tuple(f'band{b}_logratio' for b in range(6)) + ('chroma_ratio', 'VIF_pixel')
_LOG_FLOOR = 1e-8
SNAP = 1e-8          # values within SNAP of their ideal are set to the ideal (removes round-off at identity)


def _lower_is_better(name):
    return name.endswith('_std') or name.startswith(('GMSD', 'dE')) or name.endswith(('_l2', '_l2_q95'))


def _build_spec(use_deep):
    """List of (feature name, direction, ideal). direction +1: higher is better; -1: lower is better."""
    spec = []
    for n in EXTENDED_NAMES:
        if n in DROPPED or n in _TWO_SIDED or n == 'orientation_sim':
            continue
        spec.append((n, -1, 0.0) if _lower_is_better(n) else (n, +1, 1.0))
    spec.append(('orientation_sim_masked', +1, 1.0))
    for b in range(6):
        spec += [(f'band{b}_loss', -1, 0.0), (f'band{b}_gain', -1, 0.0)]
    spec += [('chroma_loss', -1, 0.0), ('chroma_gain', -1, 0.0), ('VIF_loss', -1, 0.0), ('VIF_gain', -1, 0.0)]
    spec += [('log_MSE', -1, np.log10(_LOG_FLOOR)), ('log_blockMSE_q99', -1, np.log10(_LOG_FLOOR))]
    if use_deep:
        spec += [(n, -1, 0.0) if _lower_is_better(n) else (n, +1, 1.0) for n in DEEP_NAMES]
    return spec


SPEC_V2 = _build_spec(False)            # v2: 68 handcrafted features
SPEC_V3 = _build_spec(True)            # v3: 68 handcrafted + 20 deep features
FEATURES_V2 = tuple(n for n, _, _ in SPEC_V2)
FEATURES_V3 = tuple(n for n, _, _ in SPEC_V3)


def spec_arrays(spec):
    """(names, directions, ideal vector z*) for a feature specification."""
    return [n for n, _, _ in spec], np.array([d for _, d, _ in spec]), np.array([i for _, _, i in spec])


def extract_supplement(ref, dist):
    """Two further features (order = SUPPLEMENT_NAMES).

    orientation_sim_masked: gradient-orientation agreement over pixels where either image has a
        gradient; exactly 1 for identical images (f18 of v1 is 0.5 in flat regions).
    log_blockMSE_q99: log10 of the 99th percentile of the 16x16-block mean squared error, a
        direct local error magnitude.
    """
    y1, y2 = gray(ref), gray(dist)
    sob = lambda z, dx, dy: cv2.Sobel(z, cv2.CV_64F, dx, dy, ksize=3, borderType=_B)
    gx1, gy1, gx2, gy2 = sob(y1, 1, 0), sob(y1, 0, 1), sob(y2, 1, 0), sob(y2, 0, 1)
    g1, g2 = np.hypot(gx1, gy1), np.hypot(gx2, gy2)
    w = np.maximum(g1, g2)
    m = w > 1e-3
    if m.any():
        cosang = np.clip((gx1 * gx2 + gy1 * gy2)[m] / np.maximum(g1[m] * g2[m], 1e-12), -1, 1)
        ori = float(((1 + cosang) / 2 * w[m]).sum() / w[m].sum())
    else:
        ori = 1.0
    err = ((ref - dist) ** 2).mean(axis=2)
    blocks = _area(err, 16) if min(err.shape) >= 16 else err
    return np.array([ori, float(np.log10(np.quantile(blocks, 0.99) + _LOG_FLOOR))])


def feature_vector(raw, supplement, mse, deep=None):
    """Map raw features to the feature vector z (order = FEATURES_V2 or FEATURES_V3).

    raw: the 66 values of extract_extended_features (array, or mapping name -> value / column);
    supplement: the 2 values of extract_supplement; mse: mean squared error in [0,1]^2;
    deep: optional mapping / array of DEEP_NAMES. Works on scalars or equal-length arrays.

    Every value lies on the same side of its ideal: similarity terms are <= 1,
    distance terms are >= 0, and two-sided quantities are split into a 'loss' and a 'gain' part.
    For identical images z equals the ideal vector z* exactly. Values are rounded to single
    precision, the precision in which the tree ensemble's split thresholds are defined.
    """
    get = (lambda n: np.asarray(raw[n], dtype=np.float64)) if hasattr(raw, 'keys') or hasattr(raw, 'columns') \
        else (lambda n: np.asarray(raw, dtype=np.float64)[..., EXTENDED_NAMES.index(n)])
    sup = (lambda n: np.asarray(supplement[n], dtype=np.float64)) if hasattr(supplement, 'keys') or hasattr(supplement, 'columns') \
        else (lambda n: np.asarray(supplement, dtype=np.float64)[..., SUPPLEMENT_NAMES.index(n)])
    dp = None
    if deep is not None:
        dp = (lambda n: np.asarray(deep[n], dtype=np.float64)) if hasattr(deep, 'keys') or hasattr(deep, 'columns') \
            else (lambda n: np.asarray(deep, dtype=np.float64)[..., DEEP_NAMES.index(n)])
    spec = SPEC_V3 if deep is not None else SPEC_V2
    cols = []
    for name, direction, ideal in spec:
        if name.endswith('_loss') or name.endswith('_gain'):
            base = name.rsplit('_', 1)[0]
            if base.startswith('band'):
                x = get(base + '_logratio')
            elif base == 'chroma':
                x = get('chroma_ratio') - 1.0
            else:
                x = get('VIF_pixel') - 1.0
            v = np.maximum(-x, 0.0) if name.endswith('_loss') else np.maximum(x, 0.0)
        elif name == 'log_MSE':
            v = np.log10(np.asarray(mse, dtype=np.float64) + _LOG_FLOOR)
        elif name in SUPPLEMENT_NAMES:
            v = sup(name)
        elif name in DEEP_NAMES:
            v = dp(name)
        else:
            v = get(name)
        v = np.minimum(v, ideal) if direction > 0 else np.maximum(v, ideal)     # keep inside the box
        v = np.where(np.abs(v - ideal) <= SNAP, ideal, v)                       # exact ideal at identity
        cols.append(v)
    z = np.stack(np.broadcast_arrays(*cols), axis=-1)
    return z.astype(np.float32).astype(np.float64)      # CatBoost compares features in single precision
