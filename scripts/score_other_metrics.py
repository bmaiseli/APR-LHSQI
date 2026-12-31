"""Score the compared metrics with PyIQA and their released weights (a GPU is recommended).

    python scripts/score_other_metrics.py CSIQ /data/CSIQ --device cuda [--metrics psnr topiq_fr] [--limit 20]

AHIQ is run with the ViT weights and the input normalization of its authors' code (https://github.com/IIGROUP/AHIQ, timm 0.5.4).
The defaults of PyIQA 0.1.17 with recent timm versions differ from them and lower its accuracy (SROCC on CSIQ: 0.829 instead of 0.863).
"""
import argparse
import os

import cv2
import pyiqa
import torch

from common import ROOT, SIZE
from apr_lhsqi.datasets import load

METRICS = {'psnr': 'PSNR', 'ssim': 'SSIM', 'ms_ssim': 'MS-SSIM', 'vif': 'VIF', 'fsim': 'FSIMc', 'mad': 'MAD', 'gmsd': 'GMSD', 'vsi': 'VSI', 'nlpd': 'NLPD',
           'wadiqam_fr': 'WaDIQaM-FR', 'pieapp': 'PieAPP', 'lpips-vgg': 'LPIPS-VGG', 'dists': 'DISTS', 'ahiq': 'AHIQ', 'topiq_fr': 'TOPIQ'}


def create(key, device):
    metric = pyiqa.create_metric(key, device=device, as_loss=False)
    if key == 'ahiq':
        import timm
        vit = timm.create_model('vit_base_patch8_224.augreg_in21k_ft_in1k', pretrained=True)
        metric.net.vit.load_state_dict(vit.state_dict())
        metric.net.default_mean = metric.net.default_std = torch.full((1, 3, 1, 1), 0.5)
    return metric


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('database', choices=list(SIZE)); ap.add_argument('folder'); ap.add_argument('--device', default='cpu'); ap.add_argument('--metrics', nargs='+', choices=list(METRICS), default=list(METRICS))
    ap.add_argument('--limit', type=int); ap.add_argument('--out', default=os.path.join(ROOT, 'output')); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    p = load(a.database, a.folder); p = p.head(a.limit) if a.limit else p; out = p[['name']].copy()
    read = lambda f: torch.from_numpy(cv2.imread(f)[:, :, ::-1].copy()).permute(2, 0, 1)[None].float().to(a.device) / 255
    for key in a.metrics:
        m = create(key, a.device)
        with torch.no_grad(): out[METRICS[key]] = [float(m(read(d), read(r)).item()) for r, d in zip(p.ref, p.dist)]
        out.to_csv(os.path.join(a.out, f'other_metrics_{a.database}.csv'), index=False); print('scored', METRICS[key], flush=True)
