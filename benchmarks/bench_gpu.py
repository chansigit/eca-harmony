"""eca-harmony's GPU version against rapids-singlecell's Harmony on one dataset, in a process of its own; prints
one JSON line. The README's comparison, for any GPU.

    python bench_gpu.py ours|ours_matched|rsc|rsc_bf16  <dataset | synN>  <reps>

ours          eca_harmony.gpu.eharmonize_gpu with its defaults (half precision, 2 clustering passes per
              iteration on 10% blocks)
ours_matched  the same with rapids-singlecell's clustering (4 passes on 5% blocks)
rsc           rapids_singlecell.preprocessing._harmony.harmonize with its defaults (float32)
rsc_bf16      the same with bfloat16=True

Input: the float32 PCs already on the GPU (CuPy), the batch labels on the host; the result stays on the GPU.
Time: best and median of the calls after the first, each synchronised. Memory: peak device memory in use
above the input (the result included). Metrics: common.knn_metrics on 30,000 sampled cells, averaged over the
results of the first three seeds.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import GpuMemoryPeak, emit, knn_metrics, load, sample_index, to_device

method, name, reps = sys.argv[1], sys.argv[2], int(sys.argv[3])
X, B, C = load(name)
idx = sample_index(len(X))
out = dict(method=method, dataset=name, cells=len(X), batches=int(len(np.unique(B))))

import cupy as cp
dev = cp.cuda.Device()
if method.startswith('ours'):
    import eca_harmony.gpu as egpu
    limit = getattr(egpu, 'MAX_CELLS', 2**31 // 32)
    if len(X) >= limit:   # (refused before the upload of a large input)
        emit(dict(out, error=f'above the cell limit of this version ({limit:,})'))
        sys.exit()
Xg = to_device(X)
del X
info = {}
if method in ('ours', 'ours_matched'):
    import eca_harmony
    from eca_harmony.gpu import eharmonize_gpu
    out['package'] = os.path.dirname(eca_harmony.__file__)
    kw = dict(max_clustering_iterations=4, block_proportion=0.05) if method == 'ours_matched' else {}

    def run(seed):
        Z, i = eharmonize_gpu(Xg, B, seed=seed, return_info=True, **kw)
        info.update(iterations=i['iterations'], precision=i['precision'])
        return Z
elif method in ('rsc', 'rsc_bf16'):
    import pandas as pd
    import rapids_singlecell
    from rapids_singlecell.preprocessing._harmony import harmonize
    out['rapids_singlecell'] = rapids_singlecell.__version__
    df = pd.DataFrame({'batch': pd.Categorical(B)})
    kw = dict(bfloat16=True) if method == 'rsc_bf16' else {}

    def run(seed):
        return harmonize(Xg, df, 'batch', rng=seed, **kw)
else:
    sys.exit(f'unknown method {method!r}')

idx_g = cp.asarray(idx)
ts, mets = [], []
with GpuMemoryPeak() as mem:
    for r in range(reps):
        dev.synchronize(); t = time.perf_counter()
        Z = run(r)
        dev.synchronize(); ts.append(time.perf_counter() - t)
        if r < 3:   # (the sampled rows only: a 100M-cell result does not need to come to the host)
            mets.append(knn_metrics(cp.asnumpy(Z[idx_g]), B[idx], C[idx]))
        del Z
later = ts[1:] or ts
out.update(first_ms=round(ts[0] * 1e3, 1), best_ms=round(min(later) * 1e3, 1),
           median_ms=round(float(np.median(later)) * 1e3, 1), extra_peak_mib=mem.extra_mib,
           metrics=[round(float(v), 4) for v in np.mean(mets, 0)], **info)
emit(out)
