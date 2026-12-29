"""Run with:  python -m pytest -q"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'scripts')]
from apr_lhsqi import APRLHSQI                                                             # noqa: E402
from apr_lhsqi.features import FEATURE_NAMES                                               # noqa: E402
from apr_lhsqi.features_extended import SPEC_V2, SPEC_V3, feature_vector, spec_arrays      # noqa: E402
from apr_lhsqi.metric import MODEL_FILES, score_v1, score_v2                               # noqa: E402
from apr_lhsqi.model import TreeEnsemble                                                   # noqa: E402
from common import features, scores                                                         # noqa: E402

EX = os.path.join(ROOT, 'examples')
EXPECTED = pd.read_csv(os.path.join(EX, 'expected_scores.csv')).set_index('test')


@pytest.mark.parametrize('version', ['v1', 'v2'])
def test_example_images(version):
    metric = APRLHSQI(version)
    for name, value in EXPECTED[version].items():
        assert metric(f'{EX}/ref.png', f'{EX}/{name}') == pytest.approx(value, abs=1e-6)


@pytest.mark.parametrize('version', ['v1', 'v2'])
def test_identical_images_score_exactly_one(version):
    x = np.random.default_rng(0).integers(0, 256, (96, 120, 3)).astype(np.uint8); x[:40] = 255      # includes a flat region
    metric = APRLHSQI(version)
    assert metric(x, x) == 1.0 and metric(np.zeros_like(x), np.zeros_like(x)) == 1.0
    y = x.copy(); y[50:60, 50:60] = 0
    assert 0 < metric(x, y) < 1


def test_v3_scores_identical_images_exactly_one():
    pytest.importorskip('torchvision')
    try:
        metric = APRLHSQI('v3')
    except Exception as e:
        pytest.skip(f'VGG-16 weights could not be downloaded: {e}')
    assert metric(f'{EX}/ref.png', f'{EX}/ref.png') == 1.0 and 0 < metric(f'{EX}/ref.png', f'{EX}/dist_blur.png') < 1


@pytest.mark.parametrize('version', ['v1', 'v2', 'v3'])
def test_models_reproduce_the_scores_of_the_paper(version):
    m = TreeEnsemble.load(MODEL_FILES[version])
    for db in ('LIVE', 'CSIQ', 'PieAPP'):
        t = features(db, deep=version == 'v3')
        if version == 'v1':
            q = score_v1(m.predict(t[list(FEATURE_NAMES)].values), t.MSE.values)
        else:
            q = score_v2(m.predict(feature_vector(t, t, t.MSE.values, t if version == 'v3' else None)), m.identity_output, t.MSE.values)
        assert np.abs(q - scores(db)[f'APR-LHSQI {version}'][:, 0]).max() < 1e-12


@pytest.mark.parametrize('version, spec, n', [('v2', SPEC_V2, 68), ('v3', SPEC_V3, 88)])
def test_monotonic(version, spec, n):
    """moving any feature towards its ideal value never lowers the prediction"""
    names, direction, ideal = spec_arrays(spec); m = TreeEnsemble.load(MODEL_FILES[version]); assert len(names) == n
    rng = np.random.default_rng(1); span = np.where(direction > 0, 1.0, np.where(ideal < 0, 8.0, 3.0))
    z = ideal - direction * span * rng.random((500, n)) ** 2; better = z + rng.random((500, n)) * (ideal - z)
    assert (m.predict(better) - m.predict(z)).min() >= -1e-12 and (m.predict(z) - m.predict(ideal)).max() <= 1e-12


def test_invalid_inputs():
    x = np.zeros((32, 32, 3), np.uint8)
    with pytest.raises(ValueError): APRLHSQI('v2')(x, x[:16])
    with pytest.raises(ValueError): APRLHSQI('v9')
