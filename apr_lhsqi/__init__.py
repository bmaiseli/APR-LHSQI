"""APR-LHSQI: full-reference image quality assessment with monotonically constrained feature fusion."""
from .metric import APRLHSQI, VERSIONS
from .stats import evaluate

__version__ = '1.0.0'
__all__ = ['APRLHSQI', 'VERSIONS', 'evaluate', '__version__']
