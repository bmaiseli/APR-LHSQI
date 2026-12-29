"""The 20 deep features of APR-LHSQI v3 (needs torch and torchvision).

For each of five VGG-16 stages (relu1_2 ... relu5_3, ImageNet weights) of the reference and the
distorted image: texture similarity (channel means), structure similarity (channel covariance),
and the mean and 95th percentile of the normalised feature distance map. Order = DEEP_NAMES.
For identical images every value is exactly ideal (1, 1, 0, 0).
"""
from __future__ import annotations

import numpy as np

from .features_extended import DEEP_NAMES


class DeepFeatures:
    def __init__(self, device: str = 'cpu'):
        import torch
        import torchvision
        self.torch, self.device = torch, device
        vgg = torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.IMAGENET1K_V1).features
        self.vgg = vgg.eval().to(device)
        for p in self.vgg.parameters():
            p.requires_grad_(False)
        self.cuts = [4, 9, 16, 23, 30]
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def _stages(self, x):
        x = (x - self.mean) / self.std
        out, start = [], 0
        for cut in self.cuts:
            x = self.vgg[start:cut](x)
            out.append(x)
            start = cut
        return out

    def __call__(self, ref: np.ndarray, dist: np.ndarray) -> np.ndarray:
        t, c = self.torch, 1e-6
        to = lambda a: t.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))[None].float().to(self.device)
        out = []
        with t.no_grad():
            for fa, fb in zip(self._stages(to(ref)), self._stages(to(dist))):
                ma, mb = fa.mean((2, 3)), fb.mean((2, 3))
                va = (fa * fa).mean((2, 3)) - ma * ma          # same formula as the covariance, so that
                vb = (fb * fb).mean((2, 3)) - mb * mb          # identical inputs give exactly 1
                cov = (fa * fb).mean((2, 3)) - ma * mb
                tex = ((2 * ma * mb + c) / (ma * ma + mb * mb + c)).mean()
                stru = ((cov + cov + c) / (va + vb + c)).mean()
                na = fa / (fa.pow(2).sum(1, keepdim=True).sqrt() + 1e-10)
                nb = fb / (fb.pow(2).sum(1, keepdim=True).sqrt() + 1e-10)
                d = (na - nb).pow(2).sum(1).flatten()
                out += [tex.item(), stru.item(), d.mean().item(), t.quantile(d, 0.95).item()]
        assert len(out) == len(DEEP_NAMES)
        return np.asarray(out, dtype=np.float64)
