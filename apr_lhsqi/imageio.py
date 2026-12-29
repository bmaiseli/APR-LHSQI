"""Image loading and the reference/distorted intensity normalisation."""
from __future__ import annotations

import os
from typing import Tuple, Union

import cv2
import numpy as np

ImageLike = Union[str, os.PathLike, np.ndarray]


def _load(img: ImageLike) -> np.ndarray:
    if isinstance(img, (str, os.PathLike)):
        arr = cv2.imread(os.fspath(img), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise FileNotFoundError(f'cannot read image: {img}')
        if arr.ndim == 3:
            arr = arr[..., :3][..., ::-1]          # BGR(A) -> RGB
        arr = np.ascontiguousarray(arr)
    else:
        arr = np.asarray(img)
    if arr.size == 0:
        raise ValueError('empty image')
    if np.iscomplexobj(arr):
        raise TypeError('complex-valued images are not supported')
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        arr = arr[..., :3]
    else:
        raise ValueError(f'unsupported image shape {arr.shape}; expected HxW or HxWxC with C=1 or C>=3')
    if arr.dtype.kind == 'i':
        raise TypeError(f'signed integer images ({arr.dtype}) are not supported; use uint or float')
    if arr.dtype.kind == 'f':
        if not np.all(np.isfinite(arr)):
            raise ValueError('image contains NaN or Inf')
        if arr.min() < 0:
            raise ValueError('floating-point image values must be non-negative')
    return arr


def _float_scale(max_value: float) -> float:
    if max_value <= 1.0:
        return 1.0
    if max_value <= 255.0:
        return 255.0
    raise ValueError('floating-point image values exceed 255; supply [0,1] or [0,255] data')


def _to01(arr: np.ndarray, scale: float) -> np.ndarray:
    if arr.dtype == bool:
        out = arr.astype(np.float64)
    elif arr.dtype.kind == 'u':
        out = arr.astype(np.float64) / np.iinfo(arr.dtype).max
    else:
        out = arr.astype(np.float64) / scale
    return np.clip(out, 0.0, 1.0)


def load_pair(reference: ImageLike, distorted: ImageLike) -> Tuple[np.ndarray, np.ndarray]:
    """Return (ref, dist) as float64 HxWx3 arrays in [0,1].

    Integer images are divided by their type's maximum. A floating-point PAIR is
    scaled with one shared factor (1 or 255) so both images use the same scale.
    """
    a, b = _load(reference), _load(distorted)
    if a.shape[:2] != b.shape[:2]:
        raise ValueError(f'reference {a.shape[:2]} and distorted {b.shape[:2]} sizes differ')
    if a.dtype.kind == 'f' and b.dtype.kind == 'f':
        s = _float_scale(max(float(a.max()), float(b.max())))
        return _to01(a, s), _to01(b, s)
    return (_to01(a, _float_scale(float(a.max())) if a.dtype.kind == 'f' else 1.0),
            _to01(b, _float_scale(float(b.max())) if b.dtype.kind == 'f' else 1.0))
