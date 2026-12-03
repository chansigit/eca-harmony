"""
Standalone Harmony batch correction, extracted from brisc
(https://github.com/briscverse/brisc, MIT license).
"""
import os

# Import threadpoolctl before anything loads an OpenMP runtime, since it sets
# KMP_DUPLICATE_LIB_OK
from .threadpoolctl import brisc_blas, threadpool_limits

# On Linux with thread pinning enabled, MKL BLAS narrows the thread affinity
# mask to one core when first executed; run a BLAS call, then re-expand it
# (same workaround as brisc/__init__.py).
if hasattr(os, 'sched_setaffinity'):
    import numpy as _np
    _np.linalg.svd([[0]])
    os.sched_setaffinity(0, range(os.cpu_count()))

from .api import harmonize, harmonize_fast

__all__ = ['harmonize', 'harmonize_fast', 'brisc_blas', 'threadpool_limits']
