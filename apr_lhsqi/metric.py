"""APR-LHSQI, versions v1, v2 and v3 of the paper. Scores lie in (0, 1]; higher is better.

v1   35 features. Q = exp(-A(E) D(P) - lambda R(E)),  P = clip(F(f), 0, 1),
     A(E) = 1 - exp(-(E / E0)^2),  D(P) = -ln(1e-12 + (1 - 1e-12) P)
v2   68 handcrafted features. Q = clip(F(f) / F(f_id), 1e-6, 1) exp(-lambda R(E))
v3   88 features: those of v2 and 20 features of a pretrained VGG-16. Same scoring rule as v2.

E is the mean squared error between the images in [0, 1], R(E) = E / (E + E0), E0 = (0.5 / 255)^2, lambda = 1e-4,
F is the tree ensemble and f_id the feature vector of identical images.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

from .features import FEATURE_NAMES, extract_features
from .features_extended import (FEATURES_V2, FEATURES_V3, SPEC_V2, SPEC_V3, extract_extended_features,
                                extract_supplement, feature_vector, spec_arrays)
from .imageio import ImageLike, load_pair
from .model import MODEL_DIR, TreeEnsemble

E0 = (0.5 / 255.0) ** 2
LAMBDA = 1e-4
VERSIONS = ('v1', 'v2', 'v3')
MODEL_FILES = {v: os.path.join(MODEL_DIR, f'APR_LHSQI_paper_{v}.npz') for v in VERSIONS}
MODEL_FEATURES = {'v1': tuple(FEATURE_NAMES), 'v2': FEATURES_V2, 'v3': FEATURES_V3}


def score_v1(prediction, mse):
    """Scoring rule of v1 from the ensemble output and the mean squared error."""
    p = np.clip(np.asarray(prediction, dtype=np.float64), 0.0, 1.0)
    mse = np.asarray(mse, dtype=np.float64)
    a = -np.expm1(-(mse / E0) ** 2)
    return np.exp(-(a * -np.log(1e-12 + (1 - 1e-12) * p) + LAMBDA * mse / (mse + E0)))


def score_v2(prediction, identity_output, mse):
    """Scoring rule of v2 and v3 from the ensemble output, its value for identical images and the mean squared error."""
    mse = np.asarray(mse, dtype=np.float64)
    p = np.clip(np.asarray(prediction, dtype=np.float64) / identity_output, 1e-6, 1.0)
    return np.exp(np.log(p) - LAMBDA * mse / (mse + E0))


def identity_output(predict, version: str) -> float:
    """Output of a prediction function for the feature vector of identical images."""
    return float(predict(spec_arrays(SPEC_V3 if version == 'v3' else SPEC_V2)[2][None])[0])


class APRLHSQI:
    """Full-reference image quality metric.

    >>> metric = APRLHSQI('v3')                 # or 'v2' (no deep network needed), or 'v1'
    >>> q = metric('reference.png', 'test.png')  # file names or uint8 / float RGB arrays of the same size

    model:   path of another model file of the same version (default: the model shipped with the package)
    device:  'cpu' or 'cuda' for the VGG-16 part of v3
    """

    def __init__(self, version: str = 'v3', model: Optional[str] = None, device: str = 'cpu'):
        if version not in VERSIONS:
            raise ValueError(f'version must be one of {VERSIONS}, got {version!r}')
        self.version = version
        self.model = TreeEnsemble.load(model or MODEL_FILES[version])
        if tuple(self.model.feature_names) != MODEL_FEATURES[version]:
            raise ValueError(f'the model file does not contain a {version} model')
        self.deep = None
        if version == 'v3':
            from .deep import DeepFeatures
            self.deep = DeepFeatures(device)
        self.identity_output = None if version == 'v1' else identity_output(self.model.predict, version)

    def features(self, reference: ImageLike, test: ImageLike):
        """Return (feature vector, mean squared error)."""
        r, d = load_pair(reference, test)
        mse = float(np.mean((r - d) ** 2))
        if self.version == 'v1':
            return extract_features(r, d), mse
        deep = self.deep(r, d) if self.deep is not None else None
        return feature_vector(extract_extended_features(r, d), extract_supplement(r, d), mse, deep), mse

    def __call__(self, reference: ImageLike, test: ImageLike) -> float:
        f, mse = self.features(reference, test)
        z = self.model.predict(f)[0]
        return float(score_v1(z, mse) if self.version == 'v1' else score_v2(z, self.identity_output, mse))
