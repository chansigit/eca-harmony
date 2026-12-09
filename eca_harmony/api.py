"""
NumPy interfaces to the two CPU implementations.

`eharmonize` is the public one (kernel: core.cpp, through fast.pyx). `brisc_harmonize` is brisc's
own implementation (kernel: brisc_kernel.pyx) with the argument handling of
`brisc.SingleCell.harmonize()`; it is kept as the reference for benchmarks and
tests and is reachable as `eca_harmony._brisc.harmonize`.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading

import numpy as np

from .threadpoolctl import brisc_blas, threadpool_limits
from .cyutils import NumaBuffer
from .brisc_kernel import harmony, normalize_rows
from .kmeans import kmeans
from . import fast as _fast
from ._checks import check_int as _check_int, check_float as _check_float
from ._labels import factorize as _factorize

__all__ = ['eharmonize', 'brisc_harmonize', 'numa_zeros']

# cells per cluster that the first assignment pass of `eharmonize` looks at
_FIRST_PASS_CELLS_PER_CLUSTER = 300
# half precision only for PCs below this in magnitude: the float16 copies of
# the PCs and (on the GPU) the corrections, up to twice as large, stay finite
HALF_LIMIT = 16384.0


def numa_zeros(shape, dtype=np.float64, *, num_threads: int) -> np.ndarray:
    """NUMA-aware drop-in replacement for `np.zeros()` (from brisc/utils.py)."""
    dtype = np.dtype(dtype)
    num_bytes = int(np.prod(shape)) * dtype.itemsize
    return np.ndarray(shape, dtype=dtype,
                      buffer=NumaBuffer(num_bytes, num_threads))


# The kernels call the BLAS from their own threads, so it is limited to one
# thread for the duration of a call. Calls from several Python threads may
# overlap: the limits are taken by the first to start and given back when the
# last one ends, in the reverse order they were set, which restores the state
# from before the first.
_limits_lock = threading.Lock()
_limits_active: list = []
_limits_users = 0


@contextlib.contextmanager
def _single_threaded_blas(num_threads: int):
    global _limits_users
    with _limits_lock:
        _limits_active.append(threadpool_limits(
            1, user_api=None if num_threads == 1 else 'blas'))
        _limits_users += 1
    try:
        yield
    finally:
        with _limits_lock:
            _limits_users -= 1
            if not _limits_users:
                for limits in reversed(_limits_active):
                    limits.__exit__(None, None, None)
                _limits_active.clear()


@contextlib.contextmanager
def _pinned(num_threads: int):
    # the team pinned for the iterations, when it has one thread per CPU (core.cpp, eh_pin)
    handle = _fast.pin_threads(num_threads)
    try:
        yield
    finally:
        _fast.unpin_threads(num_threads, handle)


def _signed64(seed: int) -> int:
    """Any integer seed as a signed 64-bit value (what `kmeans()` takes)."""
    return (seed + 2**63) % 2**64 - 2**63


def _physical_cores() -> int:
    """Number of physical cores (Linux; elsewhere the logical CPU count)."""
    try:
        cores = set()
        for cpu in os.sched_getaffinity(0):
            with open(f'/sys/devices/system/cpu/cpu{cpu}/topology/'
                      f'thread_siblings_list') as f:
                cores.add(f.read().strip())
        return len(cores) or (os.cpu_count() or 1)
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def _cpus() -> int:
    """The CPUs this process may run on (its affinity mask, e.g. a Slurm job's), not the machine's."""
    try:
        return len(os.sched_getaffinity(0)) or 1
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def eharmonize(PCs: np.ndarray,
               batch_labels: np.ndarray | list,
               *,
               num_clusters: int | None = None,
               max_iterations: int = 10,
               max_clustering_iterations: int = 2,
               block_proportion: float = 0.1,
               tolerance: float = 0.01,
               theta: float = 2,
               tau: float = 0,
               alpha: float = 0.2,
               sigma: float = 0.1,
               num_kmeans_iterations: int = 25,
               kmeans_tolerance: float = 1e-2,
               kmeans_sample: int | None = None,
               kmeans_epochs: float = 2,
               seed: int = 0,
               precision: str = 'auto',
               out: np.ndarray | None = None,
               verbose: bool = False,
               return_info: bool = False,
               num_threads: int | None = -1):
    """
    Harmony (the Harmony2 model, as in brisc) on a matrix of PCs, in an
    implementation laid out like the GPU version (see `core.cpp`): the cells
    are physically reordered once into random blocks sorted by batch, so that
    every pass reads memory sequentially, and the cells x clusters soft
    assignments are never stored. Arguments and defaults match
    `eca_harmony.gpu.eharmonize_gpu` (2 clustering passes per Harmony
    iteration, 10% blocks, centroids updated after every block,
    initialisation on a sample of 500 cells per cluster), except for the
    algorithm of that initialisation (see `kmeans_epochs`).

    The embedding differs from brisc's own code's
    (`eca_harmony._brisc.harmonize`) by about as much as a different seed
    does. Results are repeatable for a given seed, whatever `num_threads`.

    PCs: (num_cells, num_PCs). A float32 or float64 NumPy array with
    contiguous rows (C order, also a view that skips rows) is read where it
    is; anything else is first converted to a C-contiguous float32 array.

    batch_labels: one label per cell, of any type; a pandas Categorical or
    categorical Series is used as it is.

    max_clustering_iterations: at least 2 (the correction is fitted on one
    pass and applied in the next).

    kmeans_epochs: the initial centroids come from e-means (Bessa et al.
    2026, arXiv:2611.09501: mini-batch k-means with moving-average centroids)
    run for this many passes over the k-means sample; 2 passes reach the loss
    of Lloyd's algorithm run for 25 iterations. 0 = Lloyd's algorithm
    instead, for at most `num_kmeans_iterations` iterations or until its loss
    falls by less than `kmeans_tolerance`, relatively (the GPU version's
    initialisation). `kmeans_sample`: cells it runs on (default 500 per
    cluster; 0 = all).

    precision: 'float32', 'half' or 'auto'. With 'half' the two working
    arrays (a copy of the PCs and the normalised PCs, both in block order) are
    stored as float16 and converted a chunk at a time; the arithmetic is
    float32 and the result is computed from the float32 input. Working
    memory is then 4 * num_PCs bytes per cell instead of 8 * num_PCs; the
    result differs from float32's by ~1e-3 relative, far less than between
    two seeds. Needs a CPU with F16C (any x86-64 with AVX2); 'auto' = 'half'
    where available.

    out: where to write the result: a C-contiguous float32 array of the shape
    of `PCs`. It may be `PCs` itself (if that is such an array), which is
    then corrected in place and no second cells x PCs array is needed.
    By default a new array.

    num_threads: -1 or None = one thread per physical core below two million
    cells, one per logical CPU above (the CPUs this process may run on, e.g.
    a Slurm job's, not all of the machine's).

    Returns the (num_cells, num_PCs) float32 corrected embedding (`out` if
    given) and, with `return_info`, a dict with the iteration counts.
    """
    PCs_given = PCs
    # float32 or float64 with contiguous rows is read where it is; anything
    # else (other types, Fortran order) becomes a C-contiguous float32 array
    if not _fast.rows_readable(PCs):
        PCs = np.ascontiguousarray(PCs, dtype=np.float32)
    if PCs.ndim != 2:
        raise ValueError(f'PCs must be 2D, but has {PCs.ndim} dimensions')
    num_cells, num_PCs = PCs.shape
    if num_cells >= 2**31 - 1:
        raise ValueError('too many cells')
    if num_PCs < 1:
        raise ValueError('PCs must have at least one column')
    codes, num_batches = _factorize(batch_labels)
    if len(codes) != num_cells:
        raise ValueError(f'batch_labels must be 1D with length {num_cells:,} '
                         f'(the number of rows of PCs)')
    if num_clusters is None:
        num_clusters = max(min(100, int(round(num_cells / 30))), 1)
    num_clusters = _check_int(num_clusters, 'num_clusters', 1)
    if num_clusters >= num_cells:
        raise ValueError(f'num_clusters is {num_clusters:,}, but must be less '
                         f'than the number of cells ({num_cells:,})')
    max_iterations = _check_int(max_iterations, 'max_iterations', 1)
    max_clustering_iterations = _check_int(max_clustering_iterations,
                                           'max_clustering_iterations', 2)
    num_kmeans_iterations = _check_int(num_kmeans_iterations,
                                       'num_kmeans_iterations', 1)
    block_proportion = _check_float(block_proportion, 'block_proportion',
                                    lower=0, lower_open=True, upper=1)
    tolerance = _check_float(tolerance, 'tolerance', lower=0, lower_open=True,
                             allow_inf=True)
    kmeans_tolerance = _check_float(kmeans_tolerance, 'kmeans_tolerance',
                                    lower=0, lower_open=True, allow_inf=True)
    kmeans_epochs = _check_float(kmeans_epochs, 'kmeans_epochs', lower=0,
                                 lower_open=False, upper=1000)
    theta = _check_float(theta, 'theta', lower=0, lower_open=False)
    tau = _check_float(tau, 'tau', lower=0, lower_open=False)
    alpha = _check_float(alpha, 'alpha', lower=0, lower_open=True, upper=1,
                         upper_open=True)
    sigma = _check_float(sigma, 'sigma', lower=0, lower_open=True)
    seed = _check_int(seed, 'seed', -2**63, None)
    if out is not None:
        if not (isinstance(out, np.ndarray) and out.dtype == np.float32 and
                out.flags.c_contiguous and out.flags.writeable and
                out.shape == PCs.shape):
            raise ValueError(f'out must be a writeable C-contiguous float32 '
                             f'array of shape {PCs.shape}')
        # in place only if out is PCs element for element: the same start,
        # type and row step (out's rows are contiguous)
        same = out.ctypes.data == PCs.ctypes.data and \
            PCs.dtype == np.float32 and PCs.strides == out.strides
        if not same and np.may_share_memory(out, PCs):
            raise ValueError('out may be PCs itself, but must not overlap it '
                             'otherwise')
        if not same and isinstance(PCs_given, np.ndarray) and \
                np.may_share_memory(out, PCs_given):
            raise ValueError('out is PCs, which is not a C-contiguous '
                             'float32 array and so cannot be corrected in '
                             'place')
    if num_threads is None or num_threads == -1:
        # Two threads per core only pay off once the data is far bigger than
        # the cache (measured: 12% faster at 10M cells, 10-40% slower below 1M)
        num_threads = _cpus()
        if num_cells < 2_000_000:
            num_threads = min(num_threads, _physical_cores())
    else:
        num_threads = _check_int(num_threads, 'num_threads', 1)
    num_threads = min(num_threads, num_cells)
    if num_threads > 64 and brisc_blas() == 'openblas':
        num_threads = 64
    block_size = max(1, min(num_cells,
                            int(np.ceil(num_cells * block_proportion))))
    if num_cells + block_size > 2**31 - 1:
        # (the kernels count cells past a block's start in a C int)
        raise ValueError(
            f'too many cells for block_proportion={block_proportion}: cells '
            f'plus cells per block must be below 2**31')
    if kmeans_sample is None:
        kmeans_sample = 500 * num_clusters
    kmeans_sample = _check_int(kmeans_sample, 'kmeans_sample', 0, None)

    if precision not in ('float32', 'half', 'auto'):
        raise ValueError("precision must be 'float32', 'half' or 'auto'")
    if precision == 'half' and not _fast.half_supported():
        raise ValueError("precision='half' needs a build with F16C")
    half = precision != 'float32' and _fast.half_supported()

    # the working arrays, in block order: a copy of the PCs and the normalised
    # PCs, both float16 with `half`
    order = np.empty(num_cells, np.int32)
    lab = np.empty(num_cells, np.int32)
    none32, none16 = np.empty((1, 1), np.float32), np.empty((1, 1), np.uint16)
    shape = num_cells, num_PCs
    while True:
        P, Z = (none32, none32) if half else \
            (np.empty(shape, np.float32), np.empty(shape, np.float32))
        Ph, Zh = (np.empty(shape, np.uint16), np.empty(shape, np.uint16)) \
            if half else (none16, none16)
        bad = _fast.prepare(PCs, codes, num_batches, block_size, seed % 2**64,
                            order, lab, P, Ph, Z, Zh, half, HALF_LIMIT,
                            num_threads)
        if bad & 1:
            raise ValueError('PCs contains NaN/infinite values or an all-zero '
                             'row')
        if not bad & 2:
            break
        # a value too large for half precision: float32 instead
        if precision == 'half':
            raise ValueError(f'PCs has values of magnitude {HALF_LIMIT:g} or '
                             f'more, too large for precision=\'half\'; use '
                             f'\'float32\' or \'auto\'')
        half = False
        del P, Z, Ph, Zh
    if out is None:
        out = np.empty(shape, np.float32)
    # the first, penalty-free assignment pass only has to estimate the cluster
    # sizes and centroids: on as many blocks as hold this many cells per cluster
    first_blocks = int(np.ceil(_FIRST_PASS_CELLS_PER_CLUSTER * num_clusters /
                               block_size))

    # k-means on every `step`-th cell of the block order: a random sample
    # with every batch in proportion (the blocks are sorted by batch)
    if kmeans_sample == 0 or kmeans_sample >= num_cells:
        sample = _fast.half_to_float32(Zh) if half else Z  # (half: a float32 copy of all of Z)
    else:
        step = max(num_cells // max(kmeans_sample, num_clusters + 1), 1)
        sample = _fast.half_to_float32(np.ascontiguousarray(Zh[::step])) \
            if half else np.ascontiguousarray(Z[::step])
    Y = np.empty((num_clusters, num_PCs), dtype=np.float32)
    # (the BLAS, where it is used, is called from the kernel's own threads)
    with _single_threaded_blas(num_threads), _pinned(num_threads):
        if kmeans_epochs > 0:
            # e-means: moving-average centroids updated batch by batch
            _fast.emeans(sample, Y, kmeans_epochs, seed % 2**64,
                         min(num_threads, len(sample)))
            kmeans_iterations = int(np.ceil(kmeans_epochs))   # passes begun (as on the GPU)
        else:
            kmeans_iterations = _fast.kmeans(
                sample, Y, num_kmeans_iterations, min(kmeans_tolerance, 3e38),
                seed % 2**64, min(num_threads, len(sample)))
        del sample  # (with half precision, a float32 copy of part or all of Z)
        timings = np.zeros(5)
        iterations, converged, finite = _fast.run(
            PCs, P, Ph, Z, Zh, half, order, lab, Y, out, num_batches,
            block_size, max_iterations, max_clustering_iterations,
            # (an infinite tolerance as a finite one: core.cpp is built with
            # -ffast-math, which assumes no infinities)
            min(tolerance, 3e38), theta, tau, alpha, sigma, first_blocks,
            num_threads, bool(verbose), timings)
    if not finite:
        raise FloatingPointError(
            'the objective became NaN or infinite, so the result is not '
            'valid' + (' (and PCs, corrected in place, has been partly '
                       'overwritten)' if out is PCs_given else ''))
    if return_info:
        names = 'setup', 'penalty', 'clustering', 'objective', 'ridge'
        return out, dict(iterations=iterations, converged=converged,
                         kmeans_iterations=int(kmeans_iterations),
                         precision='half' if half else 'float32',
                         seconds=dict(zip(names, timings.tolist())))
    return out


def brisc_harmonize(PCs: np.ndarray,
                    batch_labels: np.ndarray | list,
              *,
              num_clusters: int | None = None,
              max_iterations: int | None = 10,
              num_kmeans_iterations: int = 25,
              kmeans_tolerance: float = 1e-2,
              kmeans_barbar: bool = False,
              num_init_iterations: int = 5,
              oversampling_factor: float = 1,
              chunk_size_kmeans: int | None = None,
              max_clustering_iterations: int = 4,
              block_proportion: float = 0.05,
              tolerance: float = 0.01,
              early_stopping: bool = False,
              clustering_tolerance: float = 0.001,
              theta: float = 2,
              tau: float = 0,
              alpha: float = 0.2,
              sigma: float = 0.1,
              chunk_size_Harmony: int | None = None,
              update_Y_per_block: bool = False,
              seed: int = 0,
              verbose: bool = False,
              num_threads: int | None = -1) -> np.ndarray:
    """
    Run Harmony (Korsunsky et al. 2019; Harmony2 variant) on a PC matrix.

    Args:
        PCs: a `(num_cells, num_PCs)` matrix of principal components. Will be
             converted to C-contiguous float32 if it is not already.
        batch_labels: length-`num_cells` batch label per cell (any dtype;
                      labels are factorized internally).
        num_clusters: number of Harmony clusters; default
                      `clip(round(num_cells / 30), 1, 100)`.
        max_iterations: max Harmony iterations; `None` = until convergence.
        num_kmeans_iterations, kmeans_tolerance, kmeans_barbar,
        num_init_iterations, oversampling_factor, chunk_size_kmeans:
            settings for the k-means initialization of the centroids.
        max_clustering_iterations: clustering iterations per Harmony iteration.
        block_proportion: fraction of cells updated per block in clustering.
        tolerance: relative objective tolerance for Harmony convergence.
        early_stopping: whether to stop clustering early on convergence
                        (requires `max_clustering_iterations >= 4`).
        clustering_tolerance: relative tolerance for early stopping.
        theta: diversity penalty weight.
        tau: discounting of theta for small batches (0 = none).
        alpha: ridge penalty for the correction (0 < alpha < 1).
        sigma: entropy weight (soft-clustering bandwidth).
        chunk_size_Harmony: cells per parallel chunk; must be a multiple of
                            16. Default `min(max(256, ceil16(num_batches)),
                            num_cells)`.
        update_Y_per_block: [not in brisc] if `True`, update the centroids
                            after every block of cells instead of once per
                            clustering iteration. `R.T @ Z` is maintained
                            exactly (no approximation); the centroids simply
                            track the soft assignments more closely, so fewer
                            `max_clustering_iterations` may be needed.
        seed: random seed.
        verbose: print the objective at each iteration.
        num_threads: number of threads; -1 or `None` = all CPUs.

    Returns:
        A `(num_cells, num_PCs)` float32 array of Harmony-corrected embeddings.
    """
    # PCs
    PCs = np.ascontiguousarray(PCs, dtype=np.float32)
    if PCs.ndim != 2:
        raise ValueError(f'PCs must be 2D, but has {PCs.ndim} dimensions')
    num_cells, num_PCs = PCs.shape
    if num_PCs < 1:
        raise ValueError('PCs must have at least one column')
    if not np.isfinite(PCs).all():
        raise ValueError('PCs contains NaN or infinite values')

    # Batch labels -> 0, 1, 2, ... (uint32)
    batch_labels = np.asarray(batch_labels)
    if batch_labels.ndim != 1 or len(batch_labels) != num_cells:
        raise ValueError(f'batch_labels must be 1D with length {num_cells:,} '
                         f'(the number of rows of PCs)')
    batch_labels, num_batches = _factorize(batch_labels)
    batch_labels = batch_labels.astype(np.uint32, copy=False)

    # Scalar parameters (same checks/defaults as brisc)
    if num_clusters is not None:
        num_clusters = _check_int(num_clusters, 'num_clusters', 1)
    max_iterations = 2_147_483_647 if max_iterations is None else \
        _check_int(max_iterations, 'max_iterations', 1)
    num_kmeans_iterations = _check_int(num_kmeans_iterations,
                                       'num_kmeans_iterations', 1)
    kmeans_tolerance = _check_float(kmeans_tolerance, 'kmeans_tolerance',
                                    lower=0, lower_open=True, allow_inf=True)
    num_init_iterations = _check_int(num_init_iterations,
                                     'num_init_iterations', 1)
    oversampling_factor = _check_float(oversampling_factor,
                                       'oversampling_factor', lower=0,
                                       lower_open=True)
    if not kmeans_barbar and (num_init_iterations != 5 or
                              oversampling_factor != 1):
        raise ValueError('num_init_iterations and oversampling_factor can '
                         'only be specified when kmeans_barbar=True')
    max_clustering_iterations = _check_int(max_clustering_iterations,
                                           'max_clustering_iterations', 1)
    block_proportion = _check_float(block_proportion, 'block_proportion',
                                    lower=0, lower_open=True, upper=1)
    tolerance = _check_float(tolerance, 'tolerance', lower=0, lower_open=True,
                             allow_inf=True)
    if early_stopping and max_clustering_iterations < 4:
        raise ValueError('max_clustering_iterations must be ≥ 4 when '
                         'early_stopping=True')
    clustering_tolerance = _check_float(clustering_tolerance,
                                        'clustering_tolerance', lower=0,
                                        lower_open=True, allow_inf=True)
    theta = _check_float(theta, 'theta', lower=0, lower_open=False)
    tau = _check_float(tau, 'tau', lower=0, lower_open=False)
    alpha = _check_float(alpha, 'alpha', lower=0, lower_open=True, upper=1,
                         upper_open=True)
    sigma = _check_float(sigma, 'sigma', lower=0, lower_open=True)
    if chunk_size_kmeans is not None:
        chunk_size_kmeans = _check_int(chunk_size_kmeans,
                                       'chunk_size_kmeans', 1)
    if chunk_size_Harmony is not None:
        chunk_size_Harmony = _check_int(chunk_size_Harmony,
                                        'chunk_size_Harmony', 1)
        if chunk_size_Harmony % 16:
            raise ValueError(f'chunk_size_Harmony is {chunk_size_Harmony:,}, '
                             f'but must be a multiple of 16')
    seed = _check_int(seed, 'seed', -2**63, None)

    # Threads
    if num_threads is None or num_threads == -1:
        num_threads = _cpus()
    else:
        num_threads = _check_int(num_threads, 'num_threads', 1)
    if num_threads > 64 and brisc_blas() == 'openblas':
        num_threads = 64  # OpenBLAS can't handle more
    # The k-means code splits the cells among the threads it asked for; with
    # fewer (OMP_THREAD_LIMIT, nested parallelism) it would skip cells and
    # index missing per-thread buffers, so ask for no more than a team gets
    num_threads = _fast.team_size(num_threads)

    # Size-dependent defaults/bounds
    if num_clusters is None:
        num_clusters = max(min(100, int(round(num_cells / 30))), 1)
    elif num_clusters >= num_cells:
        raise ValueError(f'num_clusters is {num_clusters:,}, but must be less '
                         f'than the number of cells ({num_cells:,})')
    if chunk_size_kmeans is None:
        chunk_size_kmeans = min(4096, num_cells)
    elif chunk_size_kmeans >= num_cells:
        raise ValueError(f'chunk_size_kmeans is {chunk_size_kmeans:,}, but '
                         f'must be less than the number of cells '
                         f'({num_cells:,})')
    if chunk_size_Harmony is None:
        chunk_size_Harmony = min(max(256, (num_batches + 15) // 16 * 16),
                                 num_cells)
    elif chunk_size_Harmony >= num_cells:
        raise ValueError(f'chunk_size_Harmony is {chunk_size_Harmony:,}, but '
                         f'must be less than the number of cells '
                         f'({num_cells:,})')

    # Z = row-normalized PCs
    Z = numa_zeros((num_cells, num_PCs), dtype=np.float32,
                   num_threads=num_threads)
    cluster_labels = numa_zeros(num_cells, dtype=np.uint32,
                                num_threads=num_threads)
    is_mac = sys.platform == 'darwin'
    normalize_rows(arr=PCs, out=Z, num_threads=num_threads, is_mac=is_mac)

    # k-means on Z to initialize the centroids Y. `Y` and `Y_new` swap every
    # iteration, so after an odd number of iterations the result is in `Y_new`.
    Y = np.empty((num_clusters, num_PCs), dtype=np.float32)
    Y_new = np.empty((num_clusters, num_PCs), dtype=np.float32)
    with _single_threaded_blas(num_threads):
        iterations_until_convergence = kmeans(
            X=Z, cluster_labels=cluster_labels, centroids=Y,
            centroids_new=Y_new,
            num_cells_per_cluster=np.empty(num_clusters, dtype=np.uint32),
            cell_norms=np.array([], dtype=np.float32),
            kmeans_barbar=kmeans_barbar,
            num_init_iterations=num_init_iterations,
            num_kmeans_iterations=num_kmeans_iterations,
            tolerance=kmeans_tolerance,
            oversampling_factor=oversampling_factor, seed=_signed64(seed),
            chunk_size=chunk_size_kmeans, is_mac=is_mac,
            num_threads=num_threads)
    if iterations_until_convergence & 1:
        Y = Y_new
    del Y_new, cluster_labels
    Y = Y[:num_clusters]

    # Harmony: overwrites Z in place with the corrected embedding
    num_threads = min(num_threads, num_cells)
    with _single_threaded_blas(num_threads):
        harmony(PCs=PCs, Z=Z, Y=Y, batch_labels=batch_labels,
                num_batches=num_batches, max_iterations=max_iterations,
                max_clustering_iterations=max_clustering_iterations,
                block_proportion=block_proportion, tolerance=tolerance,
                early_stopping=early_stopping,
                clustering_tolerance=clustering_tolerance, theta=theta,
                tau=tau, alpha=alpha, sigma=sigma,
                chunk_size=chunk_size_Harmony, seed=seed % 2**64,
                verbose=verbose,
                num_threads=num_threads,
                online_Y=bool(update_Y_per_block))
    return Z
