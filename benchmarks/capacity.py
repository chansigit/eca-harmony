"""How many cells fit: eca-harmony's GPU version corrects synthetic PCs in place on the GPU (out=PCs, the least
memory), one size per process; prints one JSON line. Above the implementation's cell limit (2**31 / 32, about
67M cells, in 0.2.x) the call is refused: the line then records the error.

    python capacity.py <millions of cells> [reps]

Reports the first call's time (CUDA start-up excluded: a small call runs first), the best of the later ones
(each on a fresh copy of the input, made outside the timing), the peak device memory in use including the
input, and the metrics of 30,000 sampled cells before and after.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import GpuMemoryPeak, emit, knn_metrics, load, sample_index, to_device

millions = float(sys.argv[1]); reps = int(sys.argv[2]) if len(sys.argv) > 2 else 2
name = f'syn{sys.argv[1]}'
X, B, C = load(name)
idx = sample_index(len(X))
out = dict(dataset=name, cells=len(X), batches=int(len(np.unique(B))), input_gib=round(X.nbytes / 2**30, 1))

import cupy as cp
from eca_harmony.gpu import eharmonize_gpu
dev = cp.cuda.Device()
eharmonize_gpu(np.random.default_rng(0).standard_normal((4096, X.shape[1]), dtype=np.float32),
               np.arange(4096) % 2, max_iterations=1)   # CUDA start-up
out['before'] = [round(float(v), 4) for v in knn_metrics(np.asarray(X[idx]), B[idx], C[idx])]
ts = []
try:
    with GpuMemoryPeak() as mem:   # (the input is uploaded inside: it is counted, being the corrected array)
        for r in range(reps):
            Xg = to_device(X)
            dev.synchronize(); t = time.perf_counter()
            Z, info = eharmonize_gpu(Xg, B, out=Xg, return_info=True)
            dev.synchronize(); ts.append(time.perf_counter() - t)
            Zs = cp.asnumpy(Z[cp.asarray(idx)])
            del Z, Xg
    out.update(first_s=round(ts[0], 2), best_later_s=round(min(ts[1:] or ts), 2), iterations=info['iterations'],
               precision=info['precision'], peak_gib=round((mem.peak - mem.base) / 1024, 1),
               finite=bool(np.isfinite(Zs).all()),
               after=[round(float(v), 4) for v in knn_metrics(Zs, B[idx], C[idx])])
except Exception as e:
    out['error'] = f'{type(e).__name__}: {str(e)[:200]}'
free, total = dev.mem_info
out['device_gib'] = round(total / 2**30, 1)
emit(out)
