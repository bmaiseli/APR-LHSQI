"""Oblivious decision-tree ensemble (CatBoost format), evaluated with NumPy only.

Leaf index: bit k (k = 0 .. depth-1) is set when feature[feature_index[t, k]] > border[t, k].
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from typing import Sequence

import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')


@dataclass
class TreeEnsemble:
    feature_index: np.ndarray      # (T, D) int, 0-based
    border: np.ndarray             # (T, D) float
    leaf_values: np.ndarray        # (T, 2**D) float
    depth: np.ndarray              # (T,) int
    scale: float
    bias: float
    feature_names: Sequence[str]
    description: str = ''
    identity_output: float = float('nan')   # output for the feature vector of identical images (v2 and v3)

    def __post_init__(self):
        self.feature_index = np.asarray(self.feature_index, dtype=np.int64)
        self.border = np.asarray(self.border, dtype=np.float64)
        self.leaf_values = np.asarray(self.leaf_values, dtype=np.float64)
        self.depth = np.asarray(self.depth, dtype=np.int64).ravel()
        self.feature_names = [str(n) for n in self.feature_names]
        t = len(self.feature_index)
        if self.border.shape != self.feature_index.shape or len(self.depth) != t or len(self.leaf_values) != t:
            raise ValueError('inconsistent tree array shapes')

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float32)).astype(np.float64)      # CatBoost compares in single precision
        if X.shape[1] != len(self.feature_names):
            raise ValueError(f'expected {len(self.feature_names)} features, got {X.shape[1]}')
        out = np.zeros(X.shape[0])
        for t in range(self.feature_index.shape[0]):
            leaf = np.zeros(X.shape[0], dtype=np.int64)
            for k in range(int(self.depth[t])):
                leaf |= (X[:, self.feature_index[t, k]] > self.border[t, k]).astype(np.int64) << k
            out += self.leaf_values[t, leaf]
        return self.scale * out + self.bias

    # ------------------------------------------------------------------ files
    @classmethod
    def load(cls, path: str) -> 'TreeEnsemble':
        """Read a model file (.npz)."""
        z = np.load(path, allow_pickle=False)
        return cls(z['feature_index'], z['border'], z['leaf_values'], z['depth'], float(z['scale']), float(z['bias']),
                   z['feature_names'], str(z['description']), float(z['identity_output']))

    def save(self, path: str) -> None:
        np.savez_compressed(path, feature_index=self.feature_index, border=self.border, leaf_values=self.leaf_values,
                            depth=self.depth, scale=self.scale, bias=self.bias, feature_names=np.array(self.feature_names),
                            description=np.array(self.description), identity_output=self.identity_output)

    @classmethod
    def from_catboost(cls, model, feature_names, description='') -> 'TreeEnsemble':
        """Convert a fitted CatBoostRegressor with numerical features."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'model.json')
            model.save_model(path, format='json')
            with open(path) as fh:
                spec = json.load(fh)
        trees = spec['oblivious_trees']
        columns = {i: int(f.get('flat_feature_index', f.get('feature_index', i)))
                   for i, f in enumerate(spec['features_info']['float_features'])}
        dmax = max(len(t['splits']) for t in trees)
        index = np.zeros((len(trees), dmax), np.int64); border = np.zeros((len(trees), dmax))
        depth = np.zeros(len(trees), np.int64); leaves = np.zeros((len(trees), 2 ** dmax))
        for i, t in enumerate(trees):
            depth[i] = len(t['splits'])
            for k, s in enumerate(t['splits']):
                index[i, k] = columns[s['float_feature_index']]; border[i, k] = s['border']
            leaves[i, :len(t['leaf_values'])] = t['leaf_values']
        scale, bias = spec.get('scale_and_bias', [1.0, [0.0]])
        return cls(index, border, leaves, depth, float(scale), float(bias[0] if isinstance(bias, (list, tuple)) else bias),
                   feature_names, description)
