"""Shared helpers of the benchmark scripts: the data, the integration metrics and the GPU memory polling.

Data directory (``ECA_BENCH_DATA``, default ``./benchdata``):
  <name>.npz         the five real datasets (export_data.py): X (cells x 50 PCs, float32), batch, cell_type
  synthetic.npy      synthetic PCs, made from hypomap's by make_synthetic.py (float32, cells x 50), with
  synthetic_batch.npy / synthetic_cell_type.npy   their labels (int32)
"""
import json
import os
import threading
import time

import numpy as np

DATASETS = ('dkd', 'gtex_v9', 'hypomap', 'immune_cell_atlas', 'mouse_pancreas_atlas')
DATA = os.environ.get('ECA_BENCH_DATA', os.path.join(os.getcwd(), 'benchdata'))


def load(name):
    """(X, batch, cell_type) of a real dataset, or of the first N cells of the synthetic data for
    name = 'synN' (N in millions, e.g. 'syn10', 'syn0.5'). X stays memory-mapped for the synthetic data."""
    if name.startswith('syn'):
        n = int(round(float(name[3:]) * 1e6))
        X = np.load(os.path.join(DATA, 'synthetic.npy'), mmap_mode='r')
        if n > len(X):
            raise ValueError(f'{name}: synthetic.npy has only {len(X):,} cells (make_synthetic.py --cells)')
        B = np.load(os.path.join(DATA, 'synthetic_batch.npy'), mmap_mode='r')[:n]
        C = np.load(os.path.join(DATA, 'synthetic_cell_type.npy'), mmap_mode='r')[:n]
        return X[:n], np.ascontiguousarray(B), np.ascontiguousarray(C)
    d = np.load(os.path.join(DATA, name + '.npz'))
    return np.ascontiguousarray(d['X'], dtype=np.float32), d['batch'].astype(np.int64), d['cell_type'].astype(np.int64)


def sample_index(n, size=30000):
    """The 30,000 cells (or all) the metrics are computed on: the same for every method."""
    return np.sort(np.random.default_rng(0).choice(n, min(size, n), replace=False))


def knn_metrics(Zs, Bs, Cs, k=30):
    """Integration metrics on sampled cells (rows Zs, batches Bs, cell types Cs), from their k nearest
    neighbours among the sample: batch mixing (entropy of the neighbours' batches over log of the number of
    batches), cell-type purity (fraction of neighbours of the same type) and its average over cell types.
    The same statistics as the README's (not a standard benchmark such as scIB)."""
    Zs = np.asarray(Zs, dtype=np.float32)
    sq = (Zs ** 2).sum(1)
    nb = int(Bs.max()) + 1
    ent = np.empty(len(Zs)); pur = np.empty(len(Zs))
    for s in range(0, len(Zs), 2000):
        d = sq[s:s + 2000, None] - 2 * Zs[s:s + 2000] @ Zs.T + sq[None]
        d[np.arange(d.shape[0]), np.arange(s, s + d.shape[0])] = np.inf
        nn = np.argpartition(d, k, 1)[:, :k]
        cnt = np.stack([(Bs[nn] == b).sum(1) for b in range(nb)], 1) / k
        ent[s:s + 2000] = -(cnt * np.log(np.where(cnt > 0, cnt, 1))).sum(1) / np.log(nb)
        pur[s:s + 2000] = (Cs[nn] == Cs[s:s + 2000, None]).mean(1)
    macro = np.mean([pur[Cs == c].mean() for c in np.unique(Cs)])
    return np.array([ent.mean(), pur.mean(), macro])


def to_device(X, chunk=1 << 22):
    """A float32 CuPy copy of X (also a memory map), uploaded a chunk of rows at a time: no second host copy."""
    import cupy as cp
    out = cp.empty(X.shape, dtype=cp.float32)
    for s in range(0, len(X), chunk):
        out[s:s + chunk] = cp.asarray(np.ascontiguousarray(X[s:s + chunk], dtype=np.float32))
    cp.cuda.Device().synchronize()
    return out


class GpuMemoryPeak:
    """Peak device memory in use (cudaMemGetInfo, polled every 0.5 ms) above what was in use at start, in MiB."""

    def __init__(self):
        import cupy as cp
        self.dev = cp.cuda.Device()

    def used(self):
        free, total = self.dev.mem_info
        return (total - free) / 2**20

    def __enter__(self):
        self.base = self.used(); self.peak = self.base; self.stop = False
        self.th = threading.Thread(target=self._poll, daemon=True); self.th.start()
        return self

    def _poll(self):
        while not self.stop:
            self.peak = max(self.peak, self.used()); time.sleep(0.0005)

    def __exit__(self, *exc):
        self.stop = True; self.th.join()

    @property
    def extra_mib(self):
        return round(self.peak - self.base)


def device_info():
    """GPU, driver, CUDA and package versions, for the head of a results file."""
    info = {}
    try:
        import cupy as cp
        p = cp.cuda.runtime.getDeviceProperties(0)
        info.update(gpu=p['name'].decode(), compute_capability=f"{p['major']}.{p['minor']}",
                    sms=p['multiProcessorCount'], memory_gib=round(p['totalGlobalMem'] / 2**30, 1),
                    driver=cp.cuda.runtime.driverGetVersion(), cupy=cp.__version__)
    except Exception as e:
        info['gpu_error'] = str(e)
    for mod in ('eca_harmony', 'rapids_singlecell', 'numpy'):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, '__version__', None) or _dist_version(mod)
        except Exception:
            pass
    try:
        import eca_harmony
        info['eca_harmony_path'] = os.path.dirname(eca_harmony.__file__)   # (a build from source has no version)
    except Exception:
        pass
    return info


def _dist_version(mod):
    from importlib.metadata import version, PackageNotFoundError
    for name in (mod.replace('_', '-'), mod):
        try:
            return version(name)
        except PackageNotFoundError:
            pass
    return None


def emit(record):
    print(json.dumps(record), flush=True)
