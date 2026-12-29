"""The reliability and running-time tests of the paper (Tables 7 and 8), from the KADID-10k reference images.

    python scripts/run_reliability_speed.py /data/KADID-10k --device cuda [--references 40]

Writes identical_images.csv, severity_scores.csv and speed.csv to the folder `output`; copy them to data/reliability to
use them in make_reliability_table.py. Needs PyIQA for TOPIQ.
"""
import argparse
import glob
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
import pyiqa
import torch

from common import ROOT
from apr_lhsqi import APRLHSQI
from apr_lhsqi.features_extended import extract_extended_features, extract_supplement, feature_vector
from apr_lhsqi.imageio import load_pair
from apr_lhsqi.metric import score_v2

LEVELS = 20
NOISE, BLUR, QUALITY = np.geomspace(1, 60, LEVELS), np.geomspace(.3, 6, LEVELS), np.linspace(98, 3, LEVELS).round().astype(int)


def distort(x, kind, level, seed):
    if kind == 'noise':      # the same noise pattern with a larger amplitude
        return np.clip(x + NOISE[level] * np.random.default_rng(seed).standard_normal(x.shape), 0, 255).round().astype(np.uint8)
    if kind == 'blur':
        return np.clip(cv2.GaussianBlur(x.astype(np.float64), (41, 41), BLUR[level], borderType=cv2.BORDER_REFLECT_101), 0, 255).round().astype(np.uint8)
    return cv2.imdecode(cv2.imencode('.jpg', x[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(QUALITY[level])])[1], cv2.IMREAD_COLOR)[:, :, ::-1].copy()


def handcrafted(pair):
    cv2.setNumThreads(1); r, d = load_pair(*pair)
    return extract_extended_features(r, d), extract_supplement(r, d), float(((r - d) ** 2).mean())


def topiq_score(metric, ref, test, device):
    t = lambda v: torch.from_numpy(np.ascontiguousarray(v)).to(device).permute(2, 0, 1)[None].float() / 255
    with torch.no_grad(): return float(metric(t(test), t(ref)).item())


def score_all(pairs, pool, v2, v3, topiq, device):
    raw, sup, mse = (np.array(v) for v in zip(*pool.map(handcrafted, pairs))); deep = np.array([v3.deep(*load_pair(*p)) for p in pairs])
    s = lambda m, z: score_v2(m.model.predict(z), m.identity_output, mse)
    return pd.DataFrame({'mse': mse, 'v2': s(v2, feature_vector(raw, sup, mse)), 'v3': s(v3, feature_vector(raw, sup, mse, deep)), 'TOPIQ': [topiq_score(topiq, *p, device) for p in pairs]})


def median_ms(f, n):
    f(); f(); t = []
    for _ in range(n):
        a = time.perf_counter(); f(); t.append(time.perf_counter() - a)
    return np.median(t) * 1000


def peak_mb(f):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); f(); return torch.cuda.max_memory_allocated() / 2 ** 20


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder'); ap.add_argument('--device', default='cpu'); ap.add_argument('--references', type=int, default=40, help='reference images in the severity test')
    ap.add_argument('--repeats', type=int, nargs=2, default=(10, 3), help='timing repeats for the small and the large image'); ap.add_argument('--out', default=os.path.join(ROOT, 'output')); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    files = sorted({os.path.basename(f): f for f in glob.glob(os.path.join(a.folder, '**', 'I*.png'), recursive=True) if re.fullmatch(r'I\d+\.png', os.path.basename(f))}.items())
    if not files: raise SystemExit(f'no reference images (I01.png ...) found under {a.folder}')
    names = [n for n, _ in files]; read = lambda n: cv2.imread(dict(files)[n])[:, :, ::-1].copy(); print(len(names), 'reference images')
    v2, v3, topiq = APRLHSQI('v2'), APRLHSQI('v3', device=a.device), pyiqa.create_metric('topiq_fr', device=a.device, as_loss=False)
    use = [names[i] for i in np.unique(np.linspace(0, len(names) - 1, min(a.references, len(names))).round().astype(int))]
    with ProcessPoolExecutor() as pool:
        rows = [score_all([(x, x) for x in map(read, names[i:i + 8])], pool, v2, v3, topiq, a.device) for i in range(0, len(names), 8)]
        t = pd.concat(rows, ignore_index=True); t.insert(0, 'ref', names); t.to_csv(os.path.join(a.out, 'identical_images.csv'), index=False); print('identical images done', flush=True)
        S = []
        for i, n in enumerate(use, 1):
            x = read(n); keys = [(k, l) for k in ('noise', 'blur', 'jpeg') for l in range(LEVELS)]; q = score_all([(x, distort(x, k, l, names.index(n))) for k, l in keys], pool, v2, v3, topiq, a.device)
            q.insert(0, 'ref', n); q.insert(1, 'kind', [k for k, _ in keys]); q.insert(2, 'level', [l + 1 for _, l in keys]); S.append(q)
            pd.concat(S).to_csv(os.path.join(a.out, 'severity_scores.csv'), index=False); print(f'severity steps {i}/{len(use)}', flush=True)
    x = read(names[0]); y = distort(x, 'jpeg', 12, 0); rows = []
    for (w, h), n in zip(((512, 384), (1920, 1080)), a.repeats):
        r, d = (cv2.resize(v, (w, h), interpolation=cv2.INTER_CUBIC) for v in (x, y)); size = f'{w} x {h}'
        c3, ct = APRLHSQI('v3'), pyiqa.create_metric('topiq_fr', device='cpu', as_loss=False)
        rows += [(size, 'v2', 'CPU', median_ms(lambda: v2(r, d), n), np.nan), (size, 'v3', 'CPU', median_ms(lambda: c3(r, d), n), np.nan), (size, 'TOPIQ', 'CPU', median_ms(lambda: topiq_score(ct, r, d, 'cpu'), n), np.nan)]
        if a.device == 'cuda':      # one method on the GPU at a time, so that the memory figures are separate
            v3 = topiq = None; torch.cuda.empty_cache(); g = APRLHSQI('v3', device='cuda'); rows.append((size, 'v3', 'GPU (VGG part) + CPU', median_ms(lambda: g(r, d), n), peak_mb(lambda: g(r, d)))); g = None
            torch.cuda.empty_cache(); g = pyiqa.create_metric('topiq_fr', device='cuda', as_loss=False); rows.append((size, 'TOPIQ', 'GPU', median_ms(lambda: topiq_score(g, r, d, 'cuda'), n), peak_mb(lambda: topiq_score(g, r, d, 'cuda')))); g = None
    t = pd.DataFrame(rows, columns=['image size', 'method', 'device', 'median ms per pair', 'peak GPU memory (MB)']); t.to_csv(os.path.join(a.out, 'speed.csv'), index=False); print(t.round(1).to_string(index=False)); print('saved in', a.out)


if __name__ == '__main__':
    main()
