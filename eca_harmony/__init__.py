"""
eca_harmony: fast Harmony batch correction for the ECA project.

    from eca_harmony import eharmonize                # CPU
    from eca_harmony.gpu import eharmonize_gpu        # CUDA (needs gpu/build.sh)

Builds on brisc (https://github.com/briscverse/brisc, MIT license); brisc's
own Harmony code is kept in `eca_harmony._brisc` for benchmarking.
"""
import os

# Import threadpoolctl before anything loads an OpenMP runtime, since it sets
# KMP_DUPLICATE_LIB_OK
from .threadpoolctl import brisc_blas, threadpool_limits

# On Linux with thread pinning enabled, MKL BLAS narrows the thread affinity
# mask to one core when first executed, and so does libgomp under
# OMP_PROC_BIND when it is loaded (by .api), which made the default thread
# count 1; run a BLAS call and load .api, then put back the mask from before
# them (brisc/__init__.py widens it to every CPU instead, which undid a mask
# the user had set, e.g. with taskset)
_affinity = os.sched_getaffinity(0) if hasattr(os, 'sched_setaffinity') else None
if _affinity is not None:
    import numpy as _np
    _np.linalg.svd([[0]])

from .api import eharmonize

if _affinity is not None and os.sched_getaffinity(0) != _affinity:
    os.sched_setaffinity(0, _affinity)
del _affinity

__all__ = ['eharmonize']
