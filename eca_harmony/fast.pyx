# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
"""
The Python side of the CPU implementation behind `eharmonize`. The algorithm
itself is in core.cpp (described there): one copy, shared with the C entry
(eca_harmony.h, capi.cpp), so both give the same results. `prepare`, `kmeans`,
`emeans` and `run` here only unpack their arguments and call it. Also here:
the factorisation of the batch labels and a few helpers that need NumPy.
"""
from cython.parallel cimport parallel, threadid
from libc.stddef cimport ptrdiff_t
from libc.string cimport memcmp
from libcpp.unordered_map cimport unordered_map
from libcpp.vector cimport vector
from cpython.ref cimport PyObject
from cython.operator cimport dereference as deref
from scipy.linalg.cython_blas cimport sgemm
from openmp cimport omp_get_num_threads

from math import isnan as _py_isnan

import numpy as np


cdef extern from "core.h" nogil:
    ctypedef void (*eh_sgemm_t)(char*, char*, int*, int*, int*, float*, float*, int*, float*, int*, float*, float*,
                                int*) noexcept nogil
    void eh_set_sgemm(eh_sgemm_t sgemm)
    int eh_kernel_level()
    int eh_have_f16c()
    void eh_half_to_float(float* dst, const unsigned short* src, size_t n)
    void* eh_pin(int threads)
    void eh_unpin(int threads, void* saved)
    int eh_prepare(const char* base, ptrdiff_t step, int dbl, int N, int d, const int* batch, int B, int bs,
                   unsigned long long seed, int* order, int* lab, float* P, unsigned short* Ph, float* Z,
                   unsigned short* Zh, int h16, float half_limit, int num_threads)
    int eh_kmeans(int kl, const float* X, int M, int d, float* Y, int K, int max_iter, float tol,
                  unsigned long long seed, int num_threads)
    int eh_emeans(int kl, const float* X, int M, int d, float* Y, int K, double num_epochs, double batch_factor,
                  unsigned long long seed, int num_threads)
    int eh_run(int kl, const char* base, ptrdiff_t step, int dbl, const float* P, const unsigned short* Ph, float* Z,
               unsigned short* Zh, int h16, const int* order, const int* lab, float* Y, float* out, int N, int d,
               int K, int B, int bs, int max_iter, int n_clust, float tol, float theta, float tau, float alpha,
               float sigma, int first_blocks, int num_threads, int (*report)(int, double) except -1 nogil,
               double* tm, int* iterations, int* converged)
    double EH_EMEANS_BATCH


# kernel level 0 (kernels = 'blas', or a CPU without AVX2) multiplies with SciPy's BLAS
eh_set_sgemm(<eh_sgemm_t> sgemm)


def pin_threads(int n):
    """Pin a team of `n` threads, one per CPU, if that is all of this thread's CPUs (see eh_pin); a handle for unpin_threads."""
    return <size_t> eh_pin(n)


def unpin_threads(int n, size_t handle):
    """Give the team of `n` threads the CPU set from before pin_threads back."""
    eh_unpin(n, <void*> handle)


# Which kernels `run()` uses for its matrix products and its softmax. 'auto':
# the hand-written ones of gemm_kernels.h, AVX-512 or AVX2 as the CPU allows,
# and the BLAS with a compiled loop on other machines; 'avx2': the AVX2 ones
# even where AVX-512 is there; 'blas': always the BLAS. The environment
# variable ECA_HARMONY_KERNELS overrides this.
kernels = 'auto'


def kernel_level():
    """The kernels `run()` uses here: 2 = AVX-512, 1 = AVX2, 0 = the BLAS and a compiled loop."""
    import os
    choice = os.environ.get('ECA_HARMONY_KERNELS') or kernels
    if choice not in ('auto', 'avx2', 'blas'):
        raise ValueError(f"kernels must be 'auto', 'avx2' or 'blas', not {choice!r}")
    return 0 if choice == 'blas' else min(eh_kernel_level(), 1) if choice == 'avx2' else eh_kernel_level()


def half_to_float32(const unsigned short[:, ::1] h):
    """
    float16 values (given as their uint16 bits) as a new float32 array, with
    the F16C instructions: NumPy's own conversion is done in software and is
    more than ten times slower.
    """
    out = np.empty((h.shape[0], h.shape[1]), np.float32)
    cdef float[:, ::1] o = out
    if h.shape[0] and h.shape[1]:
        eh_half_to_float(&o[0, 0], &h[0, 0], <size_t> h.shape[0] * h.shape[1])
    return out


def rows_readable(PCs):
    """
    Whether `prepare()` and `run()` can read `PCs` where it is: a 2D NumPy
    array of float32 or float64 (native byte order, aligned) whose rows are
    contiguous. A float64 array or a view that skips rows is then never copied
    or converted as a whole.
    """
    return (isinstance(PCs, np.ndarray) and PCs.ndim == 2 and
            PCs.dtype in (np.float32, np.float64) and PCs.dtype.isnative and
            PCs.flags.aligned and (PCs.shape[1] <= 1 or PCs.strides[1] == PCs.itemsize))


def team_size(int n):
    """
    How many threads an OpenMP parallel region asking for `n` gets here: fewer
    under OMP_THREAD_LIMIT or inside another parallel region.
    """
    cdef int got = 1
    cdef int* gp = &got
    with nogil, parallel(num_threads=n):
        if threadid() == 0:
            gp[0] = omp_get_num_threads()
    return got


def half_supported():
    """Whether this build can store the working arrays as float16 (needs the F16C instructions)."""
    return bool(eh_have_f16c())


cdef inline unsigned long long mix(unsigned long long z) noexcept nogil:
    z = (z ^ (z >> 30)) * <unsigned long long> 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * <unsigned long long> 0x94D049BB133111EB
    return z ^ (z >> 31)


cdef inline size_t row_hash(const unsigned char* p, Py_ssize_t w) noexcept nogil:
    cdef unsigned long long h = <unsigned long long> 1469598103934665603   # FNV-1a
    cdef Py_ssize_t j
    for j in range(w):
        h = (h ^ p[j]) * <unsigned long long> 1099511628211
    return <size_t> mix(h)


def factorize_rows(const unsigned char[:, ::1] rows):
    """
    Rows of bytes (the items of a fixed-width string array) -> codes in order
    of first appearance (int32), and the index of the first row of each
    distinct one. A hash table, not a sort; a row equal to the one before it
    (labels usually come in runs) is not even hashed.
    """
    cdef Py_ssize_t n = rows.shape[0], w = rows.shape[1], i
    codes = np.empty(n, np.int32)
    cdef int[::1] c = codes
    cdef vector[Py_ssize_t] first
    cdef vector[int] table
    cdef size_t cap = 256, slot, u
    cdef int code, prev = -1
    cdef const unsigned char* p
    table.assign(cap, -1)
    with nogil:
        for i in range(n):
            p = &rows[i, 0]
            if prev >= 0 and memcmp(p, &rows[first[prev], 0], w) == 0:
                c[i] = prev
                continue
            slot = row_hash(p, w) & (cap - 1)
            while True:
                code = table[slot]
                if code < 0:
                    code = <int> first.size()
                    first.push_back(i)
                    table[slot] = code
                    if first.size() * 2 > cap:  # keep it at most half full
                        cap = cap * 4
                        table.assign(cap, -1)
                        for u in range(first.size()):
                            slot = row_hash(&rows[first[u], 0], w) & (cap - 1)
                            while table[slot] >= 0:
                                slot = (slot + 1) & (cap - 1)
                            table[slot] = <int> u
                    break
                if memcmp(p, &rows[first[code], 0], w) == 0:
                    break
                slot = (slot + 1) & (cap - 1)
            c[i] = code
            prev = code
    return codes, np.array(first, dtype=np.intp)


def factorize_objects(labels):
    """
    A contiguous 1D object array -> codes in order of first appearance (int32),
    and the list of the distinct labels. A dict, not a sort; an object met
    before is recognised by its address without being hashed again (the
    strings of an array that came from a pandas Categorical are few objects,
    many times each).
    """
    # (read through the data pointer: an object memoryview refuses the
    # read-only arrays that pandas hands out)
    cdef Py_ssize_t n = labels.shape[0], i
    cdef PyObject** lab = <PyObject**> <size_t> labels.ctypes.data
    codes = np.empty(n, np.int32)
    cdef int[::1] c = codes
    cdef dict seen = {}
    cdef list uniques = []
    cdef unordered_map[size_t, int] by_address
    cdef unordered_map[size_t, int].iterator it
    cdef object x, v
    cdef size_t address, previous = 0
    cdef int code = -1
    for i in range(n):
        x = <object> lab[i]
        address = <size_t> lab[i]
        if address == previous:
            c[i] = code
            continue
        it = by_address.find(address)
        if it != by_address.end():
            code = deref(it).second
        else:
            v = seen.get(x)
            if v is None:
                # (math.isnan: this module is built with -ffast-math, under
                # which a C-level NaN test is compiled away)
                if x is None or (isinstance(x, (float, np.floating)) and _py_isnan(x)):
                    raise ValueError('batch_labels contains missing values')
                code = len(uniques)
                seen[x] = code
                uniques.append(x)
            else:
                code = v
            if by_address.size() < 65536:
                by_address[address] = code
        c[i] = code
        previous = address
    return codes, uniques


def prepare(PCs, const int[::1] batch, const int B,
            const int bs, const unsigned long long seed, int[::1] order,
            int[::1] lab, float[:, ::1] P, unsigned short[:, ::1] Ph,
            float[:, ::1] Z, unsigned short[:, ::1] Zh, const bint h16,
            const float half_limit, const int num_threads):
    """
    Build the block order (`order[p]` = original index of the cell at position
    `p`, `lab[p]` = its batch) and fill, in that order, the copy of the PCs and
    the row-normalised PCs: `P` and `Z`, or `Ph` and `Zh` as float16 if `h16`.
    `PCs`: a 2D float32 or float64 array whose rows are contiguous (see
    `rows_readable`); it is read where it is. Returns 0, or 1 if a row of PCs
    is all zero or not finite; with `h16`, plus 2 if a value's magnitude is
    `half_limit` or more (then the float16 arrays are not usable).
    """
    cdef int N = PCs.shape[0], d = PCs.shape[1], bad
    cdef const char* base = <const char*> <size_t> PCs.ctypes.data
    cdef ptrdiff_t step = PCs.strides[0]
    cdef bint dbl = PCs.dtype.itemsize == 8
    with nogil:
        bad = eh_prepare(base, step, dbl, N, d, &batch[0], B, bs, seed, &order[0], &lab[0], &P[0, 0], &Ph[0, 0],
                         &Z[0, 0], &Zh[0, 0], h16, half_limit, num_threads)
    if bad < 0:
        raise MemoryError()
    return bad


def kmeans(const float[:, ::1] X, float[:, ::1] Y, const int max_iter, const float tol,
           const unsigned long long seed, const int num_threads):
    """
    Lloyd's k-means on the rows of `X` (unit length), the way the GPU version
    does it: the rows of `Y` (clusters x PCs) start as distinct random rows of
    `X` and end as the centroids (the means of their cells; a cluster that
    loses all its cells keeps its centroid). Stops when the sum of squared
    distances falls by less than `tol`, relatively, or after `max_iter`
    iterations; returns how many it did.

    The assignment step is the product of the main loop (`mm_dot`), on chunks
    in parallel; the result is repeatable for a given seed, whatever the
    number of threads.
    """
    cdef int kl = kernel_level(), it
    with nogil:
        it = eh_kmeans(kl, &X[0, 0], X.shape[0], X.shape[1], &Y[0, 0], Y.shape[0], max_iter, tol, seed, num_threads)
    if it < 0:
        raise MemoryError()
    return it


# e-means: the batch is this many times the paper's batch law (the initial step
# still comes from its step law, for that batch). The law was fitted for large
# inputs; on a sample of 50-100,000 cells it gives about 80 steps of 1-2
# thousand rows, each of which costs a fixed 100 us of thread start-up here
# (30 us of kernel launches on the GPU). With 4 times the batch, 20 steps still
# end 1.1-1.3% below the loss of Lloyd's algorithm stopped at its tolerance
# (the law's batch: 1.5-2.0%; 8 times: 0.3-0.5%).
EMEANS_BATCH = EH_EMEANS_BATCH   # (4; the C entry uses the same constant)


def emeans(const float[:, ::1] X, float[:, ::1] Y, const double num_epochs,
           const unsigned long long seed, const int num_threads):
    """
    e-means (Bessa et al. 2026, arXiv:2611.09501, Algorithm 1) on the rows of
    `X`: mini-batch k-means in which every centroid is an exponential moving
    average of the cells assigned to it. The rows of `Y` (clusters x PCs)
    start as distinct random rows of `X`; then, for `num_epochs` passes over
    the rows in a fresh random order, each batch is assigned to its nearest
    centroids and those move towards their batch means,

        N_j <- (1 - a) N_j + a n_j,    c_j <- c_j + (a n_j / N_j) (mean_j - c_j),

    with the step a annealed by a cosine from a0 to a0 / 10. The batch size and
    a0 come from the paper's fitted scaling laws (the constants are those of
    the reference implementation, faiss/contrib/e_means), with the batch
    EMEANS_BATCH times the law's (see there). Every five updates,
    centroids whose mass N_j is below a tenth of the mean are moved onto busy
    ones, drawn in proportion to their mass, splitting those in two. At the
    end each centroid is the plain mean of the cells the last pass assigned to
    it. Returns the batch size.

    A batch is assigned in parallel, with the product of the main loop
    (`mm_dot`); the result is repeatable for a given seed, whatever the
    number of threads. The paper reaches the loss of Lloyd's algorithm at convergence in
    a few passes.
    """
    cdef int kl = kernel_level(), B
    cdef double batch_factor = EMEANS_BATCH
    if not num_epochs > 0:
        raise ValueError('num_epochs must be positive')
    with nogil:
        B = eh_emeans(kl, &X[0, 0], X.shape[0], X.shape[1], &Y[0, 0], Y.shape[0], num_epochs, batch_factor, seed,
                      num_threads)
    if B < 0:
        raise MemoryError()
    return B


cdef int report_objective(int iteration, double objective) except -1 with gil:
    # (an exception here, a KeyboardInterrupt for one, stops eh_run, and run() raises it)
    print(f'iteration {iteration}: objective = {objective:.2f}')
    return 0


cdef int raise_pending() except -1:
    return -1


def run(PCs, const float[:, ::1] P, const unsigned short[:, ::1] Ph,
        float[:, ::1] Z, unsigned short[:, ::1] Zh, const bint h16,
        const int[::1] order, const int[::1] lab, float[:, ::1] Y,
        float[:, ::1] out, const int B, const int bs, const int max_iter,
        const int n_clust, const float tol, const float theta,
        const float tau, const float alpha, const float sigma,
        const int first_blocks, const int num_threads, const bint verbose,
        double[::1] tm):
    """
    Harmony on the block-ordered arrays from `prepare()`; `Y` holds the
    k-means centroids on entry. Writes the corrected PCs to `out` in the
    original cell order (`out` may be `PCs` itself; `PCs` as for `prepare()`,
    read again in the last pass with `h16`). The first, penalty-free
    pass visits only the first `first_blocks` blocks. Returns (iterations,
    converged).
    """
    cdef int N = order.shape[0], d = Y.shape[1], K = Y.shape[0], kl = kernel_level()
    cdef int status, iterations = 0, converged = 0
    cdef const char* base = <const char*> <size_t> PCs.ctypes.data
    cdef ptrdiff_t step = PCs.strides[0]
    cdef bint dbl = PCs.dtype.itemsize == 8
    cdef int (*report)(int, double) except -1 nogil
    report = NULL
    if verbose:
        report = report_objective
    if n_clust < 2:
        raise ValueError('needs at least 2 clustering passes per iteration')
    with nogil:
        status = eh_run(kl, base, step, dbl, &P[0, 0], &Ph[0, 0], &Z[0, 0], &Zh[0, 0], h16, &order[0], &lab[0],
                        &Y[0, 0], &out[0, 0], N, d, K, B, bs, max_iter, n_clust, tol, theta, tau, alpha, sigma,
                        first_blocks, num_threads, report, &tm[0], &iterations, &converged)
    if status < 0:
        raise MemoryError()
    if status == 2:
        raise_pending()   # what report_objective raised
    return iterations, bool(converged), status == 0
