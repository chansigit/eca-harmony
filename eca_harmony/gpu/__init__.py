"""
GPU Harmony and PCA: ctypes wrapper around libharmony_gpu.so (see harmony_gpu.cu).

    from eca_harmony.gpu import eharmonize_gpu, pca_gpu, warmup
    warmup()                                  # optional: pay the CUDA start-up cost up front
    pcs = pca_gpu(X_csr, output='cupy')       # or 'torch' / 'numpy'
    Z = eharmonize_gpu(pcs, batch_labels)      # stays on the GPU, same array type as the input

Only needs NumPy at run time (CuPy / PyTorch only if you pass or request their
arrays); build the library first with ./build.sh.
"""
from __future__ import annotations

import ctypes
import os
import sys
import threading

import numpy as np

from .._checks import check_float, check_int

__all__ = ['eharmonize_gpu', 'pca_gpu', 'warmup', 'free_gpu_memory',
           'half_precision_supported']

_lib = None
_lock = threading.RLock()  # the library keeps global state: one call at a time


_CUDA_LIBS = ('libnvJitLink.so', 'libcublasLt.so', 'libcublas.so',
              'libcusparse.so', 'libcusolver.so')  # in dependency order


def _preload_cuda_siblings():
    """
    The dynamic linker resolves our CUDA dependencies by name, so a copy that
    another package already loaded wins over the one we were built against.
    CuPy and PyTorch wheels load theirs piecemeal (e.g. only libcublasLt from
    the `nvidia-*-cu12` wheels), which would leave us with libraries from two
    different CUDA releases - a crash. If any of them is already loaded, load
    the rest of the same set first.
    """
    try:
        with open('/proc/self/maps') as f:
            loaded = {line.split()[-1] for line in f if '/lib' in line}
    except OSError:
        return
    have = {n: p for p in loaded for n in _CUDA_LIBS
            if os.path.basename(p).startswith(n + '.')}
    if not have or len(have) == len(_CUDA_LIBS):
        return
    import glob
    dirs = []
    for p in have.values():
        d = os.path.dirname(p)
        # pip layout: site-packages/nvidia/<component>/lib/
        for cand in [d] + glob.glob(os.path.join(d, '..', '..', '*', 'lib')):
            cand = os.path.realpath(cand)
            if cand not in dirs:
                dirs.append(cand)
    for n in _CUDA_LIBS:
        if n in have:
            continue
        for d in dirs:
            hits = sorted(glob.glob(os.path.join(d, n + '.*')))
            if hits:
                try:
                    ctypes.CDLL(hits[0], mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
                break


def _load():
    global _lib
    if _lib is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'libharmony_gpu.so')
        _preload_cuda_siblings()
        lib = ctypes.CDLL(path)
        c = ctypes
        lib.hg_run.restype = c.c_int
        lib.hg_run.argtypes = [
            c.c_void_p, c.c_void_p, c.c_longlong, c.c_int, c.c_int, c.c_int,
            c.c_int, c.c_int, c.c_float, c.c_float, c.c_float, c.c_float,
            c.c_float, c.c_int, c.c_float, c.c_longlong, c.c_ulonglong,
            c.c_int, c.c_int, c.c_int, c.c_void_p, c.c_void_p, c.c_void_p,
            c.c_int, c.c_int, c.c_int, c.c_float, c.c_longlong, c.c_int,
            c.c_float]
        lib.hg_pca.restype = c.c_int
        lib.hg_pca.argtypes = [
            c.c_void_p, c.c_void_p, c.c_void_p, c.c_longlong, c.c_int, c.c_int,
            c.c_float, c.c_longlong, c.c_int, c.c_int, c.c_int, c.c_int,
            c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p,
            c.c_void_p, c.c_void_p]
        lib.hg_warmup.restype = c.c_int
        lib.hg_warmup.argtypes = [c.c_int, c.c_longlong, c.c_int, c.c_int,
                                  c.c_int, c.c_int, c.c_int, c.c_int]
        lib.hg_half_supported.restype = c.c_int
        lib.hg_half_supported.argtypes = [c.c_int]
        lib.hg_free.restype = None
        lib.hg_last_error.restype = c.c_char_p
        lib.hg_last_error.argtypes = []
        _lib = lib
    return _lib


def _last_error():
    """': <the failed CUDA call, its code and message>', from this thread's last failure."""
    msg = _lib.hg_last_error().decode() if _lib is not None else ''
    return f': {msg}' if msg else ''


# ---- array plumbing: NumPy (host), CuPy and PyTorch (host or device)

def _kind(x):
    mod = type(x).__module__.split('.')[0]
    return mod if mod in ('cupy', 'torch') else 'numpy'


def _to_host(x):
    kind = _kind(x)
    if kind == 'cupy':
        return x.get()
    if kind == 'torch':
        return x.detach().cpu().numpy()
    return np.asarray(x)


class _Array:
    """A float32 C-contiguous 2D array plus what the C side needs to know."""

    def __init__(self, obj, kind, ptr, device):
        self.obj, self.kind, self.ptr, self.device = obj, kind, ptr, device

    @property
    def on_device(self):
        return self.device is not None


def _wrap(x, name):
    """Input array -> _Array (converting to float32 / contiguous if needed)."""
    kind = _kind(x)
    if kind == 'cupy':
        import cupy as cp
        x = cp.ascontiguousarray(x, dtype=cp.float32)
        arr = _Array(x, 'cupy', x.data.ptr, x.device.id)
    elif kind == 'torch':
        import torch
        if x.device.type not in ('cpu', 'cuda'):
            raise ValueError(f'{name} is a tensor on a {x.device.type!r} device; '
                             f'only CPU and CUDA tensors are supported')
        x = x.detach().to(torch.float32).contiguous()
        arr = _Array(x, 'torch', x.data_ptr(), x.device.index if x.is_cuda else None)
    else:
        x = np.ascontiguousarray(x, dtype=np.float32)
        arr = _Array(x, 'numpy', x.ctypes.data, None)
    if arr.obj.ndim != 2:
        raise ValueError(f'{name} must be 2D')
    return arr


def _no_huge_pages(x):
    """
    NumPy asks Linux for transparent huge pages for large arrays. When memory
    is fragmented, the first write to such an array (here: the worker threads
    copying the result into it) can stall for tens of seconds while the kernel
    compacts memory. Ordinary pages cost nothing measurable here, so opt out
    for the result array. Best effort; a no-op off Linux.
    """
    if x.nbytes < (64 << 20) or not sys.platform.startswith('linux'):
        return
    try:
        lo = (x.ctypes.data + 4095) & ~4095
        hi = (x.ctypes.data + x.nbytes) & ~4095
        ctypes.CDLL(None).madvise(ctypes.c_void_p(lo), ctypes.c_size_t(hi - lo),
                                  15)  # MADV_NOHUGEPAGE
    except Exception:
        pass


def _new(kind, shape, device):
    """Uninitialised float32 output array of the given kind."""
    if kind == 'cupy':
        import cupy as cp
        with cp.cuda.Device(device):
            x = cp.empty(shape, dtype=cp.float32)
        return _Array(x, 'cupy', x.data.ptr, device)
    if kind == 'torch':
        import torch
        x = torch.empty(shape, dtype=torch.float32, device=f'cuda:{device}')
        return _Array(x, 'torch', x.data_ptr(), device)
    if kind == 'torch-cpu':
        import torch
        x = torch.empty(shape, dtype=torch.float32, device='cpu')   # (not torch's default device)
        return _Array(x, 'torch', x.data_ptr(), None)
    if kind != 'numpy':
        raise ValueError("output must be 'numpy', 'cupy' or 'torch'")
    x = np.empty(shape, dtype=np.float32)
    _no_huge_pages(x)
    return _Array(x, 'numpy', x.ctypes.data, None)


def _wrap_out(out, shape):
    kind = _kind(out)
    ok = tuple(out.shape) == tuple(shape)
    if kind == 'cupy':
        ok = ok and out.dtype == np.float32 and out.flags.c_contiguous
        arr = _Array(out, kind, out.data.ptr, out.device.id) if ok else None
    elif kind == 'torch':
        import torch
        ok = ok and out.dtype == torch.float32 and out.is_contiguous() and \
            not out.requires_grad and out.device.type in ('cpu', 'cuda')
        arr = _Array(out, kind, out.data_ptr(),
                     out.device.index if out.is_cuda else None) if ok else None
    else:
        ok = ok and isinstance(out, np.ndarray) and out.dtype == np.float32 \
            and out.flags.c_contiguous and out.flags.writeable
        arr = _Array(out, kind, out.ctypes.data, None) if ok else None
    if not ok:
        raise ValueError(f'out must be a writeable C-contiguous float32 array '
                         f'of shape {tuple(shape)}')
    return arr


def _check_overlap(src, dst, nbytes):
    """`out` may be the input itself, but must not overlap it otherwise."""
    if src.on_device != dst.on_device or src.ptr == dst.ptr:
        return
    if src.ptr < dst.ptr + nbytes and dst.ptr < src.ptr + nbytes:
        raise ValueError('out may be PCs itself, but must not overlap it '
                         'otherwise')


def _caller_streams(device, *arrays):
    """
    The current CuPy / PyTorch streams on `device` (the GPU of the call's
    arrays, which need not be the current device) of the frameworks whose GPU
    arrays are among `arrays`, where they are not CUDA's legacy default
    stream. The library queues its work on that device's legacy default
    stream, which orders itself with the other blocking streams but not with
    non-blocking ones (PyTorch's own streams are non-blocking).
    """
    found = []
    kinds = {a.kind for a in arrays if a.on_device}
    if 'cupy' in kinds:
        import cupy as cp
        with cp.cuda.Device(device):
            s = cp.cuda.get_current_stream()
        if s.ptr != 0:
            found.append(('cupy', s))
    if 'torch' in kinds:
        import torch
        s = torch.cuda.current_stream(device)
        if s.cuda_stream != 0:
            found.append(('torch', s))
    return found


def _order_streams(streams, before, device):
    """
    Before the call (`before`), `device`'s default stream waits for what is
    queued on the caller's streams (such as the work that made the input);
    after it, the caller's streams wait for the result. With events: the host
    does not wait.
    """
    for kind, s in streams:
        if kind == 'cupy':
            import cupy as cp
            with cp.cuda.Device(device):   # (CuPy's events and null stream are the current device's)
                null = cp.cuda.Stream.null
                ev = cp.cuda.Event(disable_timing=True)
                first, then = (s, null) if before else (null, s)
                ev.record(first)
                then.wait_event(ev)
        else:
            import torch
            null = torch.cuda.default_stream(s.device)
            ev = torch.cuda.Event()
            first, then = (s, null) if before else (null, s)
            ev.record(first)
            then.wait_event(ev)


def _batch_codes(batch_labels, num_cells):
    # the same label encoder as the CPU version (no sort of the cells; a
    # pandas Categorical's codes as they are); GPU arrays of labels come to
    # the host first
    from .._labels import factorize
    categorical = any(hasattr(holder, 'codes') and hasattr(holder, 'categories')
                      for holder in (getattr(batch_labels, 'cat', None), batch_labels))
    codes, num_batches = factorize(batch_labels if categorical else _to_host(batch_labels))
    if len(codes) != num_cells:
        raise ValueError(f'batch_labels must be 1D with length {num_cells:,}')
    return codes, num_batches


def _default_clusters(N):
    return max(min(100, int(round(N / 30))), 1)


_half_ok = {}


def half_precision_supported(device=0):
    """
    Whether `precision='half'` works on this GPU: it needs tensor cores
    (compute capability 7.0 or later, i.e. Volta / RTX 20 series and newer)
    and a cuBLAS that does half-precision matrix products.
    """
    device = int(device)
    if device not in _half_ok:
        with _lock:
            rc = _load().hg_half_supported(device)
        if rc < 0:
            raise RuntimeError(f'could not initialise the GPU{_last_error()}')
        _half_ok[device] = bool(rc)
    return _half_ok[device]


def _use_half(precision, device):
    if precision not in ('auto', 'half', 'float32'):
        raise ValueError("precision must be 'auto', 'half' or 'float32'")
    if precision == 'float32':
        return False
    ok = half_precision_supported(device)
    if precision == 'half' and not ok:
        raise ValueError("precision='half' is not supported on this GPU; "
                         "use 'auto' or 'float32'")
    return ok


def eharmonize_gpu(PCs, batch_labels, *, num_clusters=None, max_iterations=10,
                  max_clustering_iterations=2, block_proportion=0.1,
                  tolerance=0.01, theta=2.0, tau=0.0, alpha=0.2, sigma=0.1,
                  num_kmeans_iterations=25, kmeans_tolerance=1e-2,
                  kmeans_sample=None, kmeans_epochs=2, half_transfer=False,
                  seed=0, num_threads=8, out=None, output=None, device=None,
                  correction_chunk=None, precision='auto', return_info=False):
    """
    Harmony on the GPU. Same model as brisc's `harmonize(...,
    update_Y_per_block=True)`; defaults are the "fast" settings
    (2 clustering iterations, 10% blocks).

    Args:
        PCs: (num_cells, num_PCs) NumPy array, CuPy array or PyTorch tensor
             (CPU or CUDA); used as float32, C-contiguous. Arrays already on
             the GPU are read in place, without a round trip through host
             memory.
        batch_labels: length-num_cells labels (any dtype; NumPy / CuPy /
                      PyTorch / list).
        out: optional preallocated (num_cells, num_PCs) float32 C-contiguous
             array or tensor for the result (may be `PCs` itself to correct in
             place).
        output: 'numpy', 'cupy' or 'torch': type of the returned array.
                Default: the same type (and device) as `PCs`. Ignored when
                `out` is given.
        device: CUDA device index. Default: the device `PCs` / `out` lives on,
                else 0.
        tau: discounts `theta` for small batches (0 = off, the default):
             batch b uses `theta * (1 - exp(-(N_b / (num_clusters * tau))**2))`,
             as in `eca_harmony.eharmonize`.
        num_threads: CPU threads used for host<->GPU staging copies.
        precision: how the working arrays (the normalised PCs, and the soft
                   assignments of the block of cells being updated) are
                   stored on the GPU. 'half': float16, 'float32', or 'auto'
                   (the default): float16 where the GPU supports it (see
                   `half_precision_supported`), else float32. Half precision
                   takes about half the GPU memory and is faster; the result
                   differs from float32's by ~1e-3 relative, far less than
                   between two seeds. The input, the corrections and the
                   output are float32 either way.
        correction_chunk: number of cells the per-batch products of the
                          correction work on at a time (default 2**18). The
                          scratch space is about 6 * (num_clusters + num_PCs)
                          bytes per cell of a chunk; the result does not
                          depend on it.
        kmeans_sample: number of (randomly chosen) cells the initialisation
                       runs on; default 500 per cluster. 0 = all cells.
        kmeans_epochs: the initial centroids come from e-means (Bessa et al.
                       2026, arXiv:2611.09501: mini-batch k-means with
                       moving-average centroids) run for this many passes
                       over that sample. 0 = Lloyd's k-means instead, for
                       at most `num_kmeans_iterations` iterations or until
                       its loss falls by less than `kmeans_tolerance`.
        half_transfer: move data to and from the GPU as float16 (the
                       correction is subtracted from the exact float32 PCs on
                       the CPU). A few percent faster; rounding is ~1e-4 but
                       it can change the number of iterations, so results can
                       differ from the exact path as much as another seed.
                       Only applies to host input and output.
        return_info: also return a dict with iteration counts and, per phase,
                     wall time in seconds (adds GPU syncs; slightly slower).

    With a GPU output the call returns without waiting for the result (like
    CuPy / PyTorch operations do): it is queued on the legacy default stream
    of the arrays' GPU, and the caller's current CuPy / PyTorch stream on that
    GPU, if another, is made to wait for it (as the default stream first
    waits for that stream). The calling thread's current CUDA device is left
    as it was, unless no CUDA context had been made on it yet (switching back
    would make one).

    PCs of magnitude 16384 or more are corrected in float32: 'auto' then
    switches to it, and 'half' raises ValueError (half_transfer is then
    ignored too).
    """
    src = _wrap(PCs, 'PCs')
    N, d = (int(v) for v in src.obj.shape)
    if N >= 2**31 // 32:
        raise ValueError('too many cells for this implementation')
    if d < 1:
        raise ValueError('PCs must have at least one column')
    if out is not None:
        dst = _wrap_out(out, (N, d))
        _check_overlap(src, dst, N * d * 4)
    dev = [a.device for a in ((src, dst) if out is not None else (src,))
           if a.on_device]
    if device is None:
        device = dev[0] if dev else 0
    if any(v != device for v in dev):
        raise ValueError('PCs, out and device must refer to the same GPU')
    if out is None:
        kind = output or src.kind
        if kind == 'torch' and output is None and not src.on_device:
            kind = 'torch-cpu'
        dst = _new(kind, (N, d), device)
    codes, B = _batch_codes(batch_labels, N)
    K = _default_clusters(N) if num_clusters is None else \
        check_int(num_clusters, 'num_clusters', 1)
    if K >= N:
        raise ValueError(f'num_clusters is {K:,}, but must be less than the '
                         f'number of cells ({N:,})')
    max_iterations = check_int(max_iterations, 'max_iterations', 1)
    max_clustering_iterations = check_int(max_clustering_iterations,
                                          'max_clustering_iterations', 1)
    if max_clustering_iterations < 2:
        raise ValueError('max_clustering_iterations must be at least 2: the '
                         'correction is fitted on one pass and applied in '
                         'the next')
    num_kmeans_iterations = check_int(num_kmeans_iterations,
                                      'num_kmeans_iterations', 1)
    block_proportion = check_float(block_proportion, 'block_proportion',
                                   lower=0, lower_open=True, upper=1)
    tolerance = check_float(tolerance, 'tolerance', lower=0, lower_open=True,
                            allow_inf=True)
    kmeans_tolerance = check_float(kmeans_tolerance, 'kmeans_tolerance',
                                   lower=0, lower_open=True, allow_inf=True)
    kmeans_epochs = check_float(kmeans_epochs, 'kmeans_epochs', lower=0,
                                lower_open=False, upper=1000)
    theta = check_float(theta, 'theta', lower=0, lower_open=False)
    tau = check_float(tau, 'tau', lower=0, lower_open=False)
    alpha = check_float(alpha, 'alpha', lower=0, lower_open=True, upper=1,
                        upper_open=True)
    sigma = check_float(sigma, 'sigma', lower=0, lower_open=True)
    num_threads = check_int(num_threads, 'num_threads', 1)
    seed = check_int(seed, 'seed', -2**63, None)
    kmeans_sample = 500 * K if kmeans_sample is None else \
        check_int(kmeans_sample, 'kmeans_sample', 0, None)
    chunk = 0 if correction_chunk is None else \
        check_int(correction_chunk, 'correction_chunk', 1, None)
    use_half = _use_half(precision, device)
    timings = np.zeros(4, dtype=np.float64)
    info = np.zeros(4, dtype=np.int32)
    streams = _caller_streams(device, src, dst)
    _order_streams(streams, True, device)
    transfer16 = bool(half_transfer)
    try:
        while True:
            with _lock:
                rc = _load().hg_run(
                    src.ptr, codes.ctypes.data, N, d, B, K, max_iterations,
                    max_clustering_iterations, block_proportion, tolerance, theta,
                    alpha, sigma, num_kmeans_iterations, kmeans_tolerance,
                    min(kmeans_sample, N), seed & (2**64 - 1), num_threads,
                    int(transfer16), int(bool(return_info)), dst.ptr,
                    timings.ctypes.data, info.ctypes.data, int(device),
                    int(src.on_device), int(dst.on_device), tau, min(chunk, N),
                    int(use_half), kmeans_epochs)
            if rc == -6:
                # a value too large for half precision (see HALF_LIMIT)
                if precision == 'half':
                    raise ValueError(
                        "PCs has values of magnitude 16384 or more, too large for "
                        "precision='half'; use 'float32' or 'auto'")
                use_half = transfer16 = False
                continue
            if rc == -3 and transfer16:
                # maybe only the float16 transfer overflowed: ask the exact data
                transfer16 = False
                continue
            break
    finally:
        # also after a failure: work already queued may still use the arrays
        _order_streams(streams, False, device)
    if rc == -3:
        raise ValueError('PCs contains NaN/infinite values or an all-zero row')
    if rc == -5:
        raise ValueError('too many cells for this implementation')
    if rc == -8:
        raise FloatingPointError('the objective became NaN or infinite, so '
                                 'there is no valid result')
    if rc:
        raise RuntimeError(f'harmony_gpu failed (code {rc}; positive = line '
                           f'of the failing CUDA call in harmony_gpu.cu){_last_error()}')
    if return_info:
        return dst.obj, dict(
            iterations=int(info[0]), kmeans_iterations=int(info[1]),
            converged=bool(info[2]), half_transfer=bool(info[3]),
            precision='half' if use_half else 'float32',
            upload=timings[0], kmeans=timings[1], harmony=timings[2],
            download=timings[3])
    return dst.obj


def pca_gpu(X, num_PCs=50, *, max_value=None, chunk_size=None,
            output='numpy', device=0, num_threads=8, return_info=False):
    """
    PCA on the GPU of a sparse cells x genes matrix whose genes are scaled to
    zero mean and unit variance (the input is typically the log-normalised
    counts of the highly variable genes; do not scale it yourself).

    Exact (covariance + eigendecomposition, not an iterative approximation)
    and chunked over cells: the dense scaled matrix only ever exists one
    `chunk_size` block of cells at a time, on the GPU.

    Args:
        X: SciPy sparse matrix (CSR preferred; float32 data and int32 indices
           are used without copying) or a dense NumPy array.
        num_PCs: number of principal components.
        max_value: clip the scaled values to [-max_value, max_value] before
                   the PCA, like `scanpy.pp.scale(max_value=10)` / Seurat's
                   `ScaleData`. Default `None`: no clipping (as brisc).
        chunk_size: cells per chunk; default about 128 MB of dense data
                    (16,777 cells for 2,000 genes).
        output: 'numpy', 'cupy' or 'torch' (a CUDA tensor): type of the
                returned scores. With 'cupy' / 'torch' they stay on the GPU
                and can go straight into `eharmonize_gpu`.
        device: CUDA device index.
        num_threads: CPU threads (statistics and host->GPU staging).
        return_info: also return a dict with `components` (num_PCs x genes),
                     `explained_variance`, `explained_variance_ratio`, `mean`
                     and `std` (the scaling applied to each gene) and per-phase
                     wall times.

    Returns:
        (num_cells, num_PCs) float32 scores; signs follow the scikit-learn /
        scanpy convention (largest-magnitude loading of each PC is positive).
    """
    import scipy.sparse as sp
    if not sp.issparse(X):
        X = sp.csr_matrix(np.asarray(X, dtype=np.float32))
    elif X.format != 'csr':
        X = X.tocsr()
    N, Gn = X.shape
    d = int(num_PCs)
    if not 1 <= d <= min(Gn, N - 1):
        raise ValueError('num_PCs must be in [1, min(num_genes, num_cells - 1)]')
    if N >= 2**31 - 1:
        raise ValueError('too many cells for this implementation')
    if max_value is not None:   # (1e-50 would be 0 as float32: no clipping at all)
        max_value = check_float(max_value, 'max_value', lower=0, lower_open=True,
                                allow_inf=True)
    dst = _new(output, (N, d), device)
    comps = np.empty((d, Gn), np.float32)
    var = np.empty(d, np.float32)
    total = ctypes.c_double(0)
    timings = np.zeros(4, dtype=np.float64)
    mean, std = np.empty(Gn, np.float64), np.empty(Gn, np.float64)
    streams = _caller_streams(device, dst)
    _order_streams(streams, True, device)   # (dst may be memory the caller's stream still writes)
    try:
        for attempt in range(2):
            if X.indices.dtype != np.int32 and X.indices.size and \
                    (X.indices.min() < 0 or X.indices.max() >= Gn):
                # (checked before the conversion to int32, which would wrap them)
                raise ValueError('X has column indices outside [0, num_genes)')
            data = np.ascontiguousarray(X.data, dtype=np.float32)
            indices = np.ascontiguousarray(X.indices, dtype=np.int32)
            indptr = np.ascontiguousarray(X.indptr, dtype=np.int64)
            # the native code trusts the row pointers to delimit the data
            if data.ndim != 1 or indices.ndim != 1 or indptr.ndim != 1 or \
                    len(indptr) != N + 1 or indptr[0] != 0 or \
                    indptr[-1] > min(len(data), len(indices)) or \
                    np.any(indptr[1:] < indptr[:-1]):
                raise ValueError('X is not a valid CSR matrix: its row pointers '
                                 'do not delimit its data')
            with _lock:
                rc = _load().hg_pca(
                    data.ctypes.data, indices.ctypes.data, indptr.ctypes.data, N,
                    Gn, d, float(max_value or 0), int(chunk_size or 0),
                    int(num_threads), int(device), int(dst.on_device),
                    int(bool(return_info)), dst.ptr, comps.ctypes.data,
                    var.ctypes.data, ctypes.byref(total), timings.ctypes.data,
                    mean.ctypes.data, std.ctypes.data)
            if rc != -2 or attempt:
                break
            X = X.copy()  # rows with unsorted or duplicate column indices
            X.sum_duplicates()
    finally:
        # also after a failure: work already queued may still use dst
        _order_streams(streams, False, device)
    if rc == -1:
        raise ValueError('X has column indices outside [0, num_genes)')
    if rc == -3:
        raise ValueError('X contains NaN or infinite values')
    if rc:
        raise RuntimeError(f'pca_gpu failed (code {rc}; positive = line of '
                           f'the failing CUDA call in harmony_gpu.cu){_last_error()}')
    if return_info:
        return dst.obj, dict(
            components=comps, explained_variance=var,
            explained_variance_ratio=var / total.value, mean=mean, std=std,
            statistics=timings[0], gram=timings[1], eigh=timings[2],
            project=timings[3])
    return dst.obj


def warmup(num_cells=0, num_PCs=50, num_batches=2, *, num_clusters=None,
           block_proportion=0.1, pca=False, device=0, precision='auto',
           background=False):
    """
    Pay the one-off start-up costs now instead of inside the first real call:
    creates the CUDA context, loads the kernels and cuBLAS (about 0.3 s) and,
    if `num_cells` is given, allocates the GPU and pinned host buffers
    `eharmonize_gpu` needs for a dataset of that size.

    Args:
        num_cells, num_PCs, num_batches, num_clusters, block_proportion:
            size of the dataset to reserve buffers for (`num_cells=0`: only
            initialise CUDA).
        pca: also initialise what `pca_gpu` needs (cuSOLVER).
        device: CUDA device index.
        background: run in a background thread and return it immediately, so
                    the start-up overlaps with e.g. loading the data. A
                    `eharmonize_gpu` / `pca_gpu` call made before it finishes
                    simply waits for it.
    """
    num_cells = check_int(num_cells, 'num_cells', 0, 2**31 // 32 - 1)
    num_PCs = check_int(num_PCs, 'num_PCs', 1)
    if num_cells:
        num_batches = check_int(num_batches, 'num_batches', 1, num_cells)
        if num_clusters is not None:
            num_clusters = check_int(num_clusters, 'num_clusters', 1, num_cells)
        block_proportion = check_float(block_proportion, 'block_proportion',
                                       lower=0, lower_open=True, upper=1)
    if background:
        t = threading.Thread(target=warmup, daemon=True, kwargs=dict(
            num_cells=num_cells, num_PCs=num_PCs, num_batches=num_batches,
            num_clusters=num_clusters, block_proportion=block_proportion,
            pca=pca, device=device, precision=precision))
        t.start()
        return t
    with _lock:
        lib = _load()
        rs = np.random.default_rng(0)
        n = 4096
        # a tiny run loads every kernel and initialises cuBLAS
        eharmonize_gpu(rs.standard_normal((n, num_PCs), dtype=np.float32),
                      np.arange(n) % 2, max_iterations=1, device=device,
                      precision=precision)
        if pca:
            import scipy.sparse as sp
            pca_gpu(sp.random(512, 64, 0.2, format='csr', dtype=np.float32,
                              random_state=0), 4, device=device)
        if num_cells:
            N = int(num_cells)
            K = _default_clusters(N) if num_clusters is None else num_clusters
            bs = max(1, min(N, int(np.ceil(N * block_proportion))))
            rc = lib.hg_warmup(int(device), N, int(num_PCs), int(K),
                               int(num_batches), (N + bs - 1) // bs, int(pca),
                               int(_use_half(precision, device)))
            if rc:
                raise RuntimeError(f'harmony_gpu warm-up failed (code {rc}){_last_error()}')


def free_gpu_memory():
    """Release the GPU and pinned host buffers kept between calls."""
    with _lock:
        _load().hg_free()
