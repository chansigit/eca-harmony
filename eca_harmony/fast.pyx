# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
"""
The CPU implementation behind `eharmonize`: the same Harmony model as brisc
(brisc_kernel.pyx), laid out like the GPU version (gpu/harmony_gpu.cu).

- The cells are physically reordered once into "block order": a random
  permutation cut into blocks, each block sorted by batch. A copy of the PCs
  and the normalised PCs `Z` are stored in that order, so every pass reads
  and writes memory sequentially instead of gathering one random row per cell.
- A block's diversity penalty is computed once per block, from the counts
  without that block's own cells (brisc: once per chunk of ~256 cells, without
  that chunk's cells). The centroids are updated after every block.
- The soft assignments `R` (cells x clusters, the largest array of Harmony)
  are never stored. A chunk of them lives in cache while its sums are taken,
  and the correction is applied to it there: the ridge regression is fitted
  on the sums of one clustering pass and applied to the soft assignments of
  the next, the iteration's last. The two passes see the same `Z` and differ
  only by one more round of centroid updates, so the embedding differs from
  the exact fit's by a fraction of what another seed changes.
- Whether an iteration is the last is therefore decided one pass before its
  end (the last pass must know whether it writes the result): its
  objective after the fitting pass is compared with the previous iteration's
  final one.
- The first, penalty-free assignment pass only visits enough blocks to
  estimate the cluster sizes and centroids (each block is a random sample).

Results are repeatable for a given seed, whatever the number of threads: the
sums are taken per group of chunks, and the groups do not depend on it.
"""
from cython.parallel cimport parallel, prange, threadid
from libc.stddef cimport ptrdiff_t
from libc.stdlib cimport malloc, free
from libc.string cimport memcmp, memcpy, memset
from libcpp.cmath cimport exp, log, sqrt, abs, cos
from libc.math cimport nextafterf
from libcpp.unordered_map cimport unordered_map
from libcpp.vector cimport vector
from cpython.ref cimport PyObject
from cython.operator cimport dereference as deref
from scipy.linalg.cython_blas cimport sgemm
from openmp cimport omp_get_wtime, omp_get_num_threads

from math import isnan as _py_isnan

import numpy as np


cdef extern from * nogil:
    """
    #include <stdint.h>
    #include <string.h>
    #if defined(__AVX__)
    #include <immintrin.h>
    // copy with non-temporal stores: the destination is not read into the cache first
    static inline void stream_copy(float* dst, const float* src, size_t n) {
        size_t i = 0;
        while (i < n && ((uintptr_t)(dst + i) & 31)) { dst[i] = src[i]; i++; }
        for (; i + 8 <= n; i += 8) _mm256_stream_ps(dst + i, _mm256_loadu_ps(src + i));
        for (; i < n; i++) dst[i] = src[i];
        _mm_sfence();
    }
    #else
    static inline void stream_copy(float* dst, const float* src, size_t n) { memcpy(dst, src, n * sizeof(float)); }
    #endif
    // float16 <-> float32, for precision='half' (the two working arrays stored as float16)
    #if defined(__F16C__)
    #define FAST_HAVE_F16C 1
    static inline void half_to_float(float* dst, const uint16_t* src, size_t n) {
        size_t i = 0;
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(src + i))));
        for (; i < n; i++) dst[i] = _cvtsh_ss(src[i]);
    }
    static inline void float_to_half(uint16_t* dst, const float* src, size_t n) {
        size_t i = 0;
        for (; i + 8 <= n; i += 8)
            _mm_storeu_si128((__m128i*)(dst + i), _mm256_cvtps_ph(_mm256_loadu_ps(src + i),
                             _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        for (; i < n; i++) dst[i] = _cvtss_sh(src[i], _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    }
    #else
    #define FAST_HAVE_F16C 0
    static inline void half_to_float(float* dst, const uint16_t* src, size_t n) {}
    static inline void float_to_half(uint16_t* dst, const float* src, size_t n) {}
    #endif
    // A batch's log diversity penalty for a block, L = theta log((E + 1) / (O + E + 1)),
    // with O the batch's counts without the block's own (Oq) and E = prb * cs
    // its expected ones; and a batch's part of the diversity term of the
    // objective. Plain loops over the clusters with nothing in the way of
    // taking the logs 8 or 16 at a time.
    #include <math.h>
    static inline void penalty_row(float* __restrict__ L, const float* __restrict__ O, const float* __restrict__ Oq,
                                   const float* __restrict__ cs, float prb, float theta, int K) {
        for (int k = 0; k < K; k++) {
            float o = O[k] - Oq[k]; o = o > 0 ? o : 0;
            float e = prb * cs[k];
            L[k] = theta * logf((e + 1.f) / (o + e + 1.f));
        }
    }
    static inline float diversity_row(const float* __restrict__ O, const float* __restrict__ cs, float prb, int K) {
        float tot = 0;
        for (int k = 0; k < K; k++) {
            float e = prb * cs[k];
            tot += O[k] * logf((O[k] + e + 1.f) / (e + 1.f));
        }
        return tot;
    }
    // e-means: a += x, and the step of a moving-average centroid towards its
    // batch mean, c += w (s / n - c), with the batch sum s also added to p
    static inline void add_row(float* __restrict__ a, const float* __restrict__ x, int d) {
        for (int j = 0; j < d; j++) a[j] += x[j];
    }
    // (in double, so that whether the compiler fuses it into FMAs does not show)
    static inline void ema_step(float* __restrict__ c, const float* __restrict__ s, double* __restrict__ p,
                                float inv_n, float w, int d) {
        for (int j = 0; j < d; j++) c[j] = (float) (c[j] + (double) w * ((double) s[j] * inv_n - c[j]));
        if (p) for (int j = 0; j < d; j++) p[j] += s[j];
    }
    // The caller's PCs are read where they are: `base` points at their first
    // element, rows are `step` bytes apart and contiguous, of float or double.
    // fetch_row: row k as d floats; prefetch_row: bring it into the cache
    // (rows are read in an unpredictable order).
    static inline void fetch_row(const char* base, ptrdiff_t step, int dbl, long k, int d, float* dst) {
        const char* p = base + k * step;
        if (dbl) {
            const double* x = (const double*) p;
            for (int j = 0; j < d; j++) dst[j] = (float) x[j];
        } else {
            memcpy(dst, p, (size_t) d * sizeof(float));
        }
    }
    static inline void prefetch_row(const char* base, ptrdiff_t step, int dbl, long k, int d) {
    #if defined(__GNUC__) || defined(__clang__)
        const char* p = base + k * step;
        for (int i = 0, n = d * (dbl ? 8 : 4); i < n; i += 64) __builtin_prefetch(p + i);
    #endif
    }
    """
    void stream_copy(float* dst, const float* src, size_t n)
    void penalty_row(float* L, const float* O, const float* Oq, const float* cs, float prb, float theta, int K)
    float diversity_row(const float* O, const float* cs, float prb, int K)
    void add_row(float* a, const float* x, int d)
    void ema_step(float* c, const float* s, double* p, float inv_n, float w, int d)
    void fetch_row(const char* base, ptrdiff_t step, int dbl, long k, int d, float* dst)
    void prefetch_row(const char* base, ptrdiff_t step, int dbl, long k, int d)
    void half_to_float(float* dst, const unsigned short* src, size_t n)
    void float_to_half(unsigned short* dst, const float* src, size_t n)
    int FAST_HAVE_F16C



cdef extern from * nogil:
    """
    #if defined(__linux__) && defined(_OPENMP)
    #include <omp.h>
    #include <pthread.h>
    #include <sched.h>
    #include <stdlib.h>
    // When the team has one thread per CPU of the calling thread's set, thread t
    // runs only on the t-th of those CPUs until eh_unpin gives every thread the
    // set back (eca-neighbors' and eca-umap's rule). Unpinned, the threads that
    // spin at the barriers get stacked on one CPU by the scheduler now and then:
    // on 16 CPUs of a shared node 15 of 40 runs on 440,000 cells took 0.5-2.4 s
    // instead of 0.28 s. With fewer threads nothing is pinned, nor inside a
    // parallel region. Returns the saved set, or NULL when nothing was pinned.
    static void* eh_pin(int threads) {
        cpu_set_t* set = (cpu_set_t*) malloc(sizeof(cpu_set_t));
        if (!set) return NULL;
        if (threads < 2 || omp_in_parallel() || sched_getaffinity(0, sizeof(*set), set) ||
            CPU_COUNT(set) != threads) { free(set); return NULL; }
        int cpus[CPU_SETSIZE], nc = 0, full = 0;
        for (int c = 0; c < CPU_SETSIZE; c++) if (CPU_ISSET(c, set)) cpus[nc++] = c;
        #pragma omp parallel num_threads(threads)
        {
            if (omp_get_num_threads() == threads) {
                cpu_set_t one;
                CPU_ZERO(&one);
                CPU_SET(cpus[omp_get_thread_num()], &one);
                pthread_setaffinity_np(pthread_self(), sizeof(one), &one);
            }
            #pragma omp master
            full = omp_get_num_threads() == threads;
        }
        if (!full) { free(set); return NULL; }
        return set;
    }
    static void eh_unpin(int threads, void* saved) {
        if (!saved) return;
        #pragma omp parallel num_threads(threads)
        pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), (cpu_set_t*) saved);
        free(saved);
    }
    #else
    static void* eh_pin(int threads) { return NULL; }
    static void eh_unpin(int threads, void* saved) {}
    #endif
    """
    void* eh_pin(int threads)
    void eh_unpin(int threads, void* saved)


def pin_threads(int n):
    """Pin a team of `n` threads, one per CPU, if that is all of this thread's CPUs (see eh_pin); a handle for unpin_threads."""
    return <size_t> eh_pin(n)


def unpin_threads(int n, size_t handle):
    """Give the team of `n` threads the CPU set from before pin_threads back."""
    eh_unpin(n, <void*> handle)

cdef extern from "gemm_kernels.h" nogil:
    int gk_level()
    int gk_pad(int level, int K)
    void gk_dot(int level, const float* Z, long n, int d, const float* Yt, int Kp,
                float* out, long ldo, int K)
    void gk_sum(int level, const float* X, const float* R, long ldr, long n, int d, int K,
                float* At, int Kp)
    void gk_apply(int level, float* Z, const float* R, long ldr, long n, int d, int K,
                  const float* W, long ldw)
    void gk_softmax(int level, float* R, long ld, long n, int K, const float* L,
                    float* counts, float c, double* acc)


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
    return 0 if choice == 'blas' else min(gk_level(), 1) if choice == 'avx2' else gk_level()


def _aligned(shape, zero=False):
    # a float32 array whose data starts on a 64-byte boundary
    n = int(np.prod(shape))
    buf = (np.zeros if zero else np.empty)(n * 4 + 64, np.uint8)
    off = (-buf.ctypes.data) % 64
    return buf[off:off + n * 4].view(np.float32).reshape(shape)


def half_to_float32(const unsigned short[:, ::1] h):
    """
    float16 values (given as their uint16 bits) as a new float32 array, with
    the F16C instructions: NumPy's own conversion is done in software and is
    more than ten times slower.
    """
    out = np.empty((h.shape[0], h.shape[1]), np.float32)
    cdef float[:, ::1] o = out
    if h.shape[0] and h.shape[1]:
        half_to_float(&o[0, 0], &h[0, 0], <size_t> h.shape[0] * h.shape[1])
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
    return bool(FAST_HAVE_F16C)


cdef inline unsigned long long mix(unsigned long long z) noexcept nogil:
    z = (z ^ (z >> 30)) * <unsigned long long> 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * <unsigned long long> 0x94D049BB133111EB
    return z ^ (z >> 31)


cdef inline bint bad_norm(float q) noexcept nogil:
    # Whether a row's sum of squares q is zero, overflowed (3e38 or more),
    # infinite or NaN. Tested on the bits: this module is built with
    # -ffast-math, under which a comparison may assume q is not NaN, and gcc 14
    # compiles `not (q > 0 and q < 3e38)` to let NaN through. For q >= 0 the
    # bits order like the values; 0x7f61b1e6 is 3e38f, and inf and NaN lie above.
    cdef unsigned int u
    memcpy(&u, &q, sizeof(float))
    u &= 0x7fffffff
    return u == 0 or u >= 0x7f61b1e6


cdef inline float inv_norm(float q) noexcept nogil:
    # 1 / sqrt(q) for a row's sum of squares, 0 for a zero row: a centroid
    # whose cells cancel out (or a corrected row that is exactly zero) stays
    # zero instead of becoming NaN, and is then equally far from every cell.
    # In double: under -Ofast a float 1/sqrt becomes rsqrt plus a Newton step,
    # whose bits differ between Intel and AMD CPUs.
    return <float> (1 / sqrt(<double> q)) if q > 0 else 0


cdef inline bint finite64(double x) noexcept nogil:
    # (on the bits: under -ffast-math a comparison may assume x is finite)
    cdef unsigned long long u
    memcpy(&u, &x, sizeof(double))
    return (u >> 52 & 0x7ff) != 0x7ff


cdef inline unsigned long long permute(unsigned long long i, unsigned long long n,
                                       int half, unsigned long long key) noexcept nogil:
    # Pseudo-random permutation of [0, n): a 4-round Feistel network on
    # 2 * half bits, re-applied until the result is below n ("cycle walking").
    # Unlike a shuffle it can be evaluated for every index independently.
    cdef unsigned long long mask = ((<unsigned long long> 1) << half) - 1, l, r, t
    cdef int rnd
    while True:
        l = i >> half
        r = i & mask
        for rnd in range(4):
            t = l ^ (mix(r + key + (<unsigned long long> rnd) * <unsigned long long> 0x9E3779B97F4A7C15) & mask)
            l = r
            r = t
        i = (l << half) | r
        if i < n:
            return i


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
    cdef int N = PCs.shape[0], d = PCs.shape[1]
    cdef const char* base = <const char*> <size_t> PCs.ctypes.data
    cdef ptrdiff_t step = PCs.strides[0]
    cdef bint dbl = PCs.dtype.itemsize == 8
    # (block counts in 64 bits: N + bs can pass 2**31)
    cdef int nblk = <int> ((<long long> N + bs - 1) / bs)
    cdef int i, j, p, q, s, e, b, k, bad = 0, half = 1
    cdef unsigned long long key = mix(seed * <unsigned long long> 0x2545F4914F6CDD1D + 1234567)
    cdef float norm, amax
    cdef double dnorm
    cdef int* perm = <int*> malloc(<size_t> N * sizeof(int))
    cdef int* cur
    cdef float* row
    cdef float* zrow
    if perm == NULL:
        raise MemoryError()
    with nogil:
        while ((<unsigned long long> 1) << (2 * half)) < <unsigned long long> N:
            half += 1
        for i in prange(N, schedule='static', num_threads=num_threads):
            perm[permute(i, N, half, key)] = i
        # counting sort by batch inside each block
        with parallel(num_threads=num_threads):
            cur = <int*> malloc(<size_t> (B + 1) * sizeof(int))
            for q in prange(nblk, schedule='dynamic'):
                s = q * bs
                e = min(N, s + bs)
                memset(cur, 0, <size_t> (B + 1) * sizeof(int))
                for p in range(s, e):
                    cur[batch[perm[p]] + 1] += 1
                for b in range(B):
                    cur[b + 1] += cur[b]
                for p in range(s, e):
                    k = perm[p]
                    b = batch[k]
                    order[s + cur[b]] = k
                    lab[s + cur[b]] = b
                    cur[b] += 1
            free(cur)
        # the rows, fetched from wherever the order says (hence the prefetch)
        with parallel(num_threads=num_threads):
            row = <float*> malloc(<size_t> 2 * d * sizeof(float))
            zrow = row + d
            for p in prange(N, schedule='static'):
                if p + 8 < N:
                    prefetch_row(base, step, dbl, order[p + 8], d)
                fetch_row(base, step, dbl, order[p], d, row)
                # in double: the products are exact there, so the order the
                # compiler sums them in no longer shows in the float result
                # (e-means would enlarge a last-bit difference)
                dnorm = 0
                for j in range(d):
                    dnorm = dnorm + <double> row[j] * row[j]
                norm = <float> dnorm
                if bad_norm(norm):
                    bad |= 1
                norm = <float> (1 / sqrt(dnorm)) if dnorm > 0 else 0
                if h16:
                    amax = 0
                    for j in range(d):
                        amax = max(amax, abs(row[j]))
                    if amax >= half_limit:
                        bad |= 2
                    float_to_half(&Ph[p, 0], row, d)
                    for j in range(d):
                        zrow[j] = row[j] * norm
                    float_to_half(&Zh[p, 0], zrow, d)
                else:
                    memcpy(&P[p, 0], row, <size_t> d * sizeof(float))
                    for j in range(d):
                        Z[p, j] = row[j] * norm
            free(row)
    free(perm)
    return bad


# The three products of the loop, on a chunk of n cells: with the hand-written
# kernels (kl = 2 for AVX-512, 1 for AVX2) or, with kl = 0, the BLAS. R is n
# rows Kp floats apart either way, and the sums are transposed, [PC][cluster]
# with rows of Kp floats (Kp = K without the kernels).

cdef inline void mm_dot(int kl, const float* Z, int n, int d, int K, int Kp, float c,
                        const float* Y, const float* Yt, float* R) noexcept nogil:
    # R = c Z Y^T (Yt is c Y^T, padded)
    cdef char tN = b'N', tT = b'T'
    cdef float zero = 0
    if kl:
        gk_dot(kl, Z, n, d, Yt, Kp, R, Kp, K)
    else:
        sgemm(&tT, &tN, &K, &n, &d, &c, <float*> Y, &d, <float*> Z, &d, &zero, R, &Kp)


cdef inline void mm_sum(int kl, const float* X, const float* R, int n, int d, int K, int Kp,
                        float* At) noexcept nogil:
    # At[d][Kp] += X^T R
    cdef char tN = b'N', tT = b'T'
    cdef float one = 1
    if kl:
        gk_sum(kl, X, R, Kp, n, d, K, At, Kp)
    else:
        sgemm(&tN, &tT, &K, &d, &n, &one, <float*> R, &Kp, <float*> X, &d, &one, At, &Kp)


cdef inline void mm_apply(int kl, float* Z, const float* R, int n, int d, int K, int Kp,
                          const float* W) noexcept nogil:
    # Z -= R W, W as [cluster][PC]
    cdef char tN = b'N'
    cdef float one = 1, neg1 = -1
    if kl:
        gk_apply(kl, Z, R, Kp, n, d, K, W, d)
    else:
        sgemm(&tN, &tN, &d, &n, &K, &neg1, <float*> W, &d, <float*> R, &Kp, &one, Z, &d)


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
    cdef int M = X.shape[0], d = X.shape[1], K = Y.shape[0], T = num_threads
    cdef int kl = kernel_level()
    cdef int Kp = gk_pad(kl, K) if kl else K
    cdef int CH = 256, nch = <int> ((<long long> M + CH - 1) / CH)
    cdef int i, j, k, t, g, ch, s, n, a, it = 0, q
    cdef float m, v, one = 1
    cdef double tot, old = -1
    cdef float* rb
    cdef float* r
    cdef float* cs
    cdef const float* x
    cdef unsigned long long state = seed * <unsigned long long> 0x9E3779B97F4A7C15 + 0x1234567
    cdef bint dup
    cdef float[:, ::1] Yt = _aligned((d, Kp), zero=True)
    cdef float[::1] cn = np.zeros(K, np.float32)                  # half the squared norms
    cdef float[:, ::1] Rbuf = _aligned((T, CH * Kp), zero=True)
    # per group of chunks (as in run, independent of the number of threads):
    # sums, counts, and the sum of the best scores
    cdef int G = min(128, nch)
    cdef float[:, ::1] Csum = np.zeros((G, K * d), np.float32)
    cdef float[:, ::1] cnt = np.zeros((G, K), np.float32)
    cdef double[:, ::1] best = np.zeros((G, 8), np.float64)
    cdef int[::1] pick = np.zeros(K, np.int32)
    with nogil:
        for k in range(K):   # K distinct random rows
            while True:
                state += <unsigned long long> 0x9E3779B97F4A7C15
                pick[k] = <int> (((mix(state) >> 32) * <unsigned long long> M) >> 32)
                dup = False
                for q in range(k):
                    if pick[q] == pick[k]:
                        dup = True
                if not dup:
                    break
            for j in range(d):
                Y[k, j] = X[pick[k], j]
        for it in range(1, max_iter + 1):
            for k in range(K):
                v = 0
                for j in range(d):
                    v = v + Y[k, j] * Y[k, j]
                    Yt[j, k] = Y[k, j]
                cn[k] = <float> 0.5 * v
            with parallel(num_threads=T):
                rb = &Rbuf[threadid(), 0]
                for g in prange(G, schedule='dynamic'):
                    memset(&Csum[g, 0], 0, <size_t> K * d * sizeof(float))
                    memset(&cnt[g, 0], 0, <size_t> K * sizeof(float))
                    best[g, 0] = 0
                    for ch in range(g * nch / G, (g + 1) * nch / G):
                        s = ch * CH
                        n = min(M, s + CH) - s
                        mm_dot(kl, &X[s, 0], n, d, K, Kp, one, &Y[0, 0], &Yt[0, 0], rb)
                        for i in range(n):
                            # the nearest centroid: the largest x.c - |c|^2 / 2
                            r = rb + <size_t> i * Kp
                            m = r[0] - cn[0]
                            a = 0
                            for j in range(1, K):
                                v = r[j] - cn[j]
                                if v > m:
                                    m = v
                                    a = j
                            best[g, 0] += m
                            cnt[g, a] += 1
                            cs = &Csum[g, a * d]
                            x = &X[s + i, 0]
                            for j in range(d):
                                cs[j] = cs[j] + x[j]
            tot = 0
            for t in range(G):
                tot += best[t, 0]
            for t in range(1, G):   # (group order, along the rows)
                for k in range(K):
                    cnt[0, k] += cnt[t, k]
                for j in range(K * d):
                    Csum[0, j] += Csum[t, j]
            tot = M - 2 * tot   # sum of squared distances (the rows have unit length)
            for k in range(K):
                m = cnt[0, k]
                if m > 0:
                    m = <float> 1 / m
                    for j in range(d):
                        Y[k, j] = Csum[0, k * d + j] * m
            if old >= 0 and old - tot < tol * old:
                break
            old = tot
    return min(it, max_iter)


# e-means: the batch is this many times the paper's batch law (the initial step
# still comes from its step law, for that batch). The law was fitted for large
# inputs; on a sample of 50-100,000 cells it gives about 80 steps of 1-2
# thousand rows, each of which costs a fixed 100 us of thread start-up here
# (30 us of kernel launches on the GPU). With 4 times the batch, 20 steps still
# end 1.1-1.3% below the loss of Lloyd's algorithm stopped at its tolerance
# (the law's batch: 1.5-2.0%; 8 times: 0.3-0.5%).
EMEANS_BATCH = 4.0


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
    cdef int M = X.shape[0], d = X.shape[1], K = Y.shape[0], T = num_threads
    cdef int kl = kernel_level()
    cdef int Kp = gk_pad(kl, K) if kl else K
    cdef int CH = 256, i, j, k, t, ch, n, a, q, e, nch, begin, rows, bsz, nsplit, half = 1
    cdef int whole = <int> num_epochs, nepoch, total_steps = 0, step = 0, last
    cdef float m, v, one = 1
    cdef double alpha, mass, w, total, thr, u, best_key, dv
    cdef float* rb
    cdef float* r
    cdef unsigned long long state = seed * <unsigned long long> 0x9E3779B97F4A7C15 + 0x1234567, key
    cdef bint dup
    # ---- the recipe: batch size and initial step from the scaling laws
    import math
    law = (0.035134, 0.134749, 0.876473, 0.813344) if d > 16 else (0.00439175, 0.134749, 0.876473, 0.813344)
    raw = law[0] * math.pow(K, law[1]) * math.pow(M, law[2]) * math.pow(num_epochs, law[3])
    def pow2(value):
        if value <= 1:
            return 1
        low = 2 ** int(math.floor(math.log2(value)))
        return low if value / low < 2 * low / value else 2 * low
    cdef int B = max(1, min(min(pow2(raw * EMEANS_BATCH), pow2(M / 2) if d > 16 else M // 2), M))
    cdef double alpha0 = min(max(0.8244 * math.pow(K, -0.4617) * math.pow(B, 0.9003) * math.pow(M, -0.4498) *
                                 math.pow(num_epochs, -0.1057), 1e-4), 1.0)
    # whole passes, then a last, partial one if num_epochs has a fraction
    epoch_rows = [M] * whole
    if num_epochs > whole:
        epoch_rows.insert(max(whole - 1, 0), int(round((num_epochs - whole) * M)))
    cdef int[::1] erows = np.array([r_ for r_ in epoch_rows if r_ > 0] or [M], np.int32)
    nepoch = erows.shape[0]
    for e in range(nepoch):
        total_steps += (erows[e] + B - 1) // B

    cdef float[:, ::1] Yt = _aligned((d, Kp), zero=True)
    cdef float[::1] cn = np.zeros(K, np.float32)                    # half the squared norms
    cdef double[::1] usage = np.full(K, 2.0 ** -16)                 # the masses N_j
    cdef float[:, ::1] Rbuf = _aligned((T, CH * Kp), zero=True)
    cdef float[:, ::1] Xb = np.empty((B, d), np.float32)            # the batch's rows,
    cdef int[::1] label = np.zeros(B, np.int32)                     # ... their nearest centroids,
    cdef float[:, ::1] bsum = np.zeros((K, d), np.float32)          # ... and per centroid their sum
    cdef double[:, ::1] psum = np.zeros((K, d), np.float64)         # the last pass's sums, counts
    cdef double[::1] pcnt = np.zeros(K, np.float64)
    cdef double[::1] bcnt = np.zeros(K, np.float64)
    cdef double[::1] keys = np.zeros(K, np.float64)
    cdef int[::1] pick = np.zeros(K, np.int32)
    cdef int[::1] unused = np.zeros(K, np.int32)
    with nogil:
        while ((<unsigned long long> 1) << (2 * half)) < <unsigned long long> M:
            half += 1
        for k in range(K):   # K distinct random rows
            while True:
                state += <unsigned long long> 0x9E3779B97F4A7C15
                pick[k] = <int> (((mix(state) >> 32) * <unsigned long long> M) >> 32)
                dup = False
                for q in range(k):
                    if pick[q] == pick[k]:
                        dup = True
                if not dup:
                    break
            for j in range(d):
                Y[k, j] = X[pick[k], j]
        for e in range(nepoch):
            last = e == nepoch - 1
            rows = erows[e]
            state += <unsigned long long> 0x9E3779B97F4A7C15
            key = mix(state)                 # this pass's order of the rows
            begin = 0
            while begin < rows:
                bsz = min(B, rows - begin)
                nch = (bsz + CH - 1) / CH
                for k in range(K):
                    dv = 0   # (in double, as in prepare)
                    for j in range(d):
                        dv = dv + <double> Y[k, j] * Y[k, j]
                        Yt[j, k] = Y[k, j]
                    cn[k] = <float> (0.5 * dv)
                # ---- the batch: fetch its rows and find their nearest centroids
                # (in parallel; a batch is a few chunks)
                for ch in prange(nch, schedule='static', num_threads=T):
                    n = min(bsz, (ch + 1) * CH) - ch * CH
                    for i in range(n):
                        memcpy(&Xb[ch * CH + i, 0],
                               &X[<int> permute(begin + ch * CH + i, M, half, key), 0],
                               <size_t> d * sizeof(float))
                    rb = &Rbuf[threadid(), 0]
                    mm_dot(kl, &Xb[ch * CH, 0], n, d, K, Kp, one, &Y[0, 0], &Yt[0, 0], rb)
                    for i in range(n):
                        # the largest x.c - |c|^2 / 2
                        r = rb + <size_t> i * Kp
                        m = r[0] - cn[0]
                        a = 0
                        for j in range(1, K):
                            v = r[j] - cn[j]
                            if v > m:
                                m = v
                                a = j
                        label[ch * CH + i] = a
                # ---- its sums and counts per centroid
                memset(&bsum[0, 0], 0, <size_t> K * d * sizeof(float))
                for k in range(K):
                    bcnt[k] = 0
                for i in range(bsz):
                    a = label[i]
                    bcnt[a] += 1
                    add_row(&bsum[a, 0], &Xb[i, 0], d)
                # ---- the moving averages take a step towards the batch means
                alpha = alpha0 * (0.1 + 0.9 * 0.5 * (1.0 + cos(3.14159265358979323846 *
                                                              min(step, total_steps) / max(1, total_steps))))
                for k in range(K):
                    usage[k] *= 1.0 - alpha
                    if bcnt[k] > 0:
                        mass = usage[k] + alpha * bcnt[k]
                        w = alpha * bcnt[k] / mass
                        ema_step(&Y[k, 0], &bsum[k, 0], &psum[k, 0] if last else NULL,
                                 <float> (1.0 / bcnt[k]), <float> w, d)
                        usage[k] = mass
                        if last:
                            pcnt[k] += bcnt[k]
                step += 1
                begin += bsz
                if step % 5 == 0:
                    # ---- revival: centroids with little mass split busy ones
                    total = 0
                    for k in range(K):
                        total += usage[k]
                    thr = 0.1 * total / K
                    nsplit = 0
                    for k in range(K):
                        if usage[k] < thr:
                            unused[nsplit] = k
                            nsplit += 1
                            keys[k] = -1e300
                        else:
                            # (drawn without replacement in proportion to the mass)
                            state += <unsigned long long> 0x9E3779B97F4A7C15
                            u = ((mix(state) >> 11) + 0.5) / 9007199254740992.0
                            keys[k] = log(usage[k]) - log(-log(u))
                    nsplit = min(nsplit, K - nsplit)
                    for i in range(nsplit):
                        q = -1
                        best_key = -1e299
                        for k in range(K):
                            if keys[k] > best_key:
                                best_key = keys[k]
                                q = k
                        if q < 0:
                            break
                        keys[q] = -1e300
                        k = unused[i]
                        # the two copies share the donor's place (told apart in
                        # one coordinate) and its mass
                        for j in range(d):
                            Y[k, j] = Y[q, j]
                        Y[k, 0] = nextafterf(Y[q, 0], <float> 3e38)
                        usage[q] *= 0.5
                        usage[k] = usage[q]
        # ---- every centroid: the mean of the cells the last pass gave it
        for k in range(K):
            if pcnt[k] > 0:
                for j in range(d):
                    Y[k, j] = <float> (psum[k, j] / pcnt[k])
    return B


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
    # with `h16` the PCs and the normalised PCs live in Ph / Zh as float16 and
    # are converted a chunk at a time, in cache; the arithmetic is float32
    # either way, and the output is computed from the caller's own rows
    cdef int N = order.shape[0], d = Y.shape[1], K = Y.shape[0]
    cdef const char* base = <const char*> <size_t> PCs.ctypes.data
    cdef ptrdiff_t step = PCs.strides[0]
    cdef bint dbl = PCs.dtype.itemsize == 8
    cdef int nblk = <int> ((<long long> N + bs - 1) / bs), T = num_threads
    # A block is cut into at most G groups of (nearly) equal size, of at least
    # 32 cells, each with its own sums, and a group into chunks of at most CH
    # cells; none of it depends on the number of threads. (The fewer groups, the
    # less to add up after a block; the more, the better shared among threads.)
    cdef int CH = 256
    cdef int G = max(1, min(64, min(N, bs) / 32))
    # kl: the kernels in use (see mm_dot). With them a thread's chunk of R has
    # its rows padded to Kp floats, so that they start on vector boundaries,
    # and so have the arrays that are added to or from those rows.
    cdef int kl = kernel_level()
    cdef int Kp = gk_pad(kl, K) if kl else K
    cdef int asz = d * Kp
    cdef float c = <float> 2 / sigma, cinv = sigma / 2
    cdef int i, j, k, b, q, q2, t, s, e, n, m, s0, e0, nch, nq, ci, it = 0, npass, \
        conv = 0, final = 0, nonfinite = 0, ch, chs, gs, r0, r1, bb, cur, slot, last, tpass, ndone, g, ng = 1
    cdef float norm, inv, a, x, ks, es, kms, ens, tot, lam, f, o, ex, cs_k, mx
    cdef double obj = 0, prev = 0, tl = omp_get_wtime(), tn
    cdef float* r
    cdef float* l
    cdef float* op
    cdef float* tp
    cdef float* rb
    cdef float* rr
    cdef float* zb
    cdef float* z2
    cdef float* pb
    cdef const float* zp
    cdef const float* pp
    # starting a parallel region costs ~0.1 ms, more than the small loops over
    # (batches x clusters) take unless there are many batches
    cdef bint big = <long long> B * K > 30000
    # (the penalty of a block is a vectorised loop: threads only pay off far later)
    cdef bint huge = <long long> B * K > 1000000
    # Z is written with non-temporal stores when it is far too big for the cache anyway
    cdef bint stream = <long long> N * d * 4 > (<long long> 64 << 20)
    if n_clust < 2:
        raise ValueError('needs at least 2 clustering passes per iteration')

    cdef float[:, ::1] O = np.zeros((B, K), np.float32)
    cdef float[:, :, ::1] Oblk = np.zeros((nblk, B, K), np.float32)
    cdef float[:, ::1] Ocur = _aligned((B, Kp), zero=True)      # the current block's counts
    cdef float[:, ::1] Lg = _aligned((B, Kp), zero=True)
    cdef float[:, ::1] Ysum = np.zeros((K, d), np.float32)
    cdef float[:, :, ::1] Yblk = np.zeros((nblk, K, d), np.float32)
    cdef float[:, ::1] Yacc = np.zeros((G, asz), np.float32)   # a group's sums R^T Z of a block
    cdef float[:, ::1] Ynew = np.zeros((G, asz), np.float32)   # ... with the corrected Z
    cdef float[:, ::1] Yt = _aligned((d, Kp), zero=True)
    cdef float[:, ::1] Tt = np.zeros((B, asz), np.float32)     # per batch, R^T P
    # (spare batches at the end, at least 8 floats: the AVX2 kernel reads up
    # to 7 floats past a row of W)
    cdef float[:, :, ::1] W = np.zeros((B + 1 + 8 // (K * d), K, d), np.float32)
    cdef float[:, ::1] icpt = np.zeros((K, d), np.float32)
    cdef float[::1] cs = np.zeros(K, np.float32)
    cdef float[::1] Nb = np.zeros(B, np.float32)
    cdef float[::1] Prb = np.zeros(B, np.float32)
    cdef float[::1] th = np.zeros(B, np.float32)
    cdef double[:, ::1] acc = np.zeros((G, 8), np.float64)   # per-group k-means / entropy sums
    cdef double[:, ::1] blkobj = np.zeros((nblk, 2), np.float64)
    cdef int[:, ::1] counts = np.zeros((nblk, B), np.int32)
    # a thread's chunk of R (zeroed: the AVX2 kernels read the padding of its
    # rows), of Z, of the corrected Z and of P
    cdef float[:, ::1] Rbuf = _aligned((T, CH * Kp), zero=True)
    cdef float[:, ::1] Zbuf = np.empty((T, CH * d), np.float32)
    cdef float[:, ::1] Z2buf = np.empty((T, CH * d), np.float32)
    cdef float[:, ::1] Pbuf = np.empty((T, CH * d), np.float32)
    # Per-batch sums (counts, and R^T P on the pass that fits the correction).
    # A block is sorted by batch and a group's chunks are contiguous, so a
    # group meets its batches in order. Every batch but its first and its last
    # lies wholly inside its cells: the group adds that batch's sums to the
    # shared arrays itself when it moves on. Its first and last batch may be
    # shared with its neighbours: those two stay in the group's slots 0 and 1
    # and are added, in group order, after the block. So nothing is added by
    # two threads at once, and always in the same order.
    cdef float[:, ::1] Oslot = _aligned((G, 2 * Kp), zero=True)
    cdef float[:, ::1] Tslot = np.zeros((G, 2 * asz), np.float32)
    cdef int[:, ::1] st = np.zeros((G, 16), np.int32)   # [g, 0] first, [g, 1] current batch

    with nogil:
        # ---- batch sizes
        for q in prange(nblk, schedule='static', num_threads=T):
            for i in range(q * bs, min(N, q * bs + bs)):
                counts[q, lab[i]] += 1
        for b in range(B):
            tot = 0
            for q in range(nblk):
                tot = tot + counts[q, b]
            Nb[b] = tot
            Prb[b] = tot / N
            if tau > 0:
                a = tot / (K * tau)
                th[b] = theta * (<float> 1 - exp(-a * a))
            else:
                th[b] = theta
        for i in range(K):
            norm = 0
            for j in range(d):
                norm = norm + Y[i, j] * Y[i, j]
            norm = inv_norm(norm)
            for j in range(d):
                Y[i, j] = Y[i, j] * norm
                Yt[j, i] = c * Y[i, j]
        tn = omp_get_wtime(); tm[0] += tn - tl; tl = tn

        # iteration 0: initial soft assignments from the k-means centroids (no
        # diversity penalty, Y fixed); then the Harmony iterations
        for it in range(0, max_iter + 1):
            npass = 1 if it == 0 else n_clust
            nq = max(1, min(first_blocks, nblk)) if it == 0 else nblk
            for ci in range(npass):
                # The correction is fitted on the pass before the last (`tpass`:
                # the sums R^T P are taken there) and applied in the last one,
                # to the soft assignments of that pass while they are in cache:
                # they are never stored.
                last = it > 0 and ci == npass - 1
                tpass = it > 0 and ci == npass - 2
                if tpass:
                    memset(&Tt[0, 0], 0, <size_t> B * asz * sizeof(float))
                for q in range(nq):
                    s0 = q * bs
                    e0 = min(N, s0 + bs)
                    # the block in ng groups of gs cells (the last one shorter), a
                    # group in nch chunks of chs cells (its last one shorter)
                    ng = max(1, min(G, (e0 - s0) / 32))
                    gs = (e0 - s0 + ng - 1) / ng   # (a block: far below 2**31)
                    ng = (e0 - s0 + gs - 1) / gs
                    nch = (gs + CH - 1) / CH
                    chs = (gs + nch - 1) / nch
                    if it > 0:
                        # log diversity penalty for this block, from the counts
                        # without the block's own cells
                        # (batch by batch, along the rows of O)
                        for k in range(K):
                            cs[k] = 0
                        for b in range(B):
                            for k in range(K):
                                cs[k] += max(O[b, k] - Oblk[q, b, k], <float> 0)
                        for b in prange(B, schedule='static', num_threads=T,
                                        use_threads_if=huge):
                            penalty_row(&Lg[b, 0], &O[b, 0], &Oblk[q, b, 0], &cs[0], Prb[b], th[b], K)
                    memset(&Ocur[0, 0], 0, <size_t> B * Kp * sizeof(float))
                    tn = omp_get_wtime(); tm[1] += tn - tl; tl = tn
                    with parallel(num_threads=T):
                        t = threadid()
                        rb = &Rbuf[t, 0]
                        zb = &Zbuf[t, 0]
                        z2 = &Z2buf[t, 0]
                        pb = &Pbuf[t, 0]
                        # A group: a fixed run of chunks, summed into its own slots
                        # in order. Groups, unlike threads, do not depend on the
                        # number of threads, nor do the sums.
                        for g in prange(ng, schedule='dynamic'):
                            memset(&Yacc[g, 0], 0, <size_t> asz * sizeof(float))
                            if last:
                                memset(&Ynew[g, 0], 0, <size_t> asz * sizeof(float))
                            memset(&Oslot[g, 0], 0, <size_t> 2 * Kp * sizeof(float))
                            if tpass:
                                memset(&Tslot[g, 0], 0, <size_t> 2 * asz * sizeof(float))
                            acc[g, 0] = 0
                            acc[g, 1] = 0
                            st[g, 0] = -1
                            st[g, 1] = -1
                            for ch in range(nch):
                                s = s0 + g * gs + ch * chs
                                e = min(min(e0, s0 + (g + 1) * gs), s + chs)
                                if s >= e:
                                    break
                                n = e - s
                                if h16:
                                    half_to_float(zb, &Zh[s, 0], <size_t> n * d)
                                    zp = zb
                                else:
                                    zp = &Z[s, 0]
                                # the chunk of R: (2 / sigma) Z Y^T, then, batch by
                                # batch, in place to the soft assignments
                                mm_dot(kl, zp, n, d, K, Kp, c, &Y[0, 0], &Yt[0, 0], rb)
                                if tpass and h16:
                                    half_to_float(pb, &Ph[s, 0], <size_t> n * d)
                                kms = 0
                                ens = 0
                                r0 = s
                                while r0 < e:
                                    bb = lab[r0]
                                    r1 = r0 + 1
                                    while r1 < e and lab[r1] == bb:
                                        r1 = r1 + 1
                                    m = r1 - r0
                                    if st[g, 0] < 0:
                                        st[g, 0] = bb
                                        st[g, 1] = bb
                                    elif bb != st[g, 1]:
                                        cur = st[g, 1]
                                        if cur != st[g, 0]:
                                            # all of batch `cur` in this block was this
                                            # group's: its sums are complete
                                            op = &Oslot[g, Kp]
                                            for j in range(Kp):
                                                Ocur[cur, j] += op[j]
                                                op[j] = 0
                                            if tpass:
                                                tp = &Tslot[g, asz]
                                                for j in range(asz):
                                                    Tt[cur, j] += tp[j]
                                                    tp[j] = 0
                                        st[g, 1] = bb
                                    slot = 0 if bb == st[g, 0] else 1
                                    op = &Oslot[g, slot * Kp]
                                    rr = rb + <size_t> (r0 - s) * Kp
                                    if kl:
                                        gk_softmax(kl, rr, Kp, m, K, &Lg[bb, 0], op, c, &acc[g, 0])
                                    else:
                                        l = &Lg[bb, 0]
                                        for i in range(m):
                                            r = rr + <size_t> i * Kp
                                            # exponents relative to the cell's largest one
                                            # (not to 2 / sigma): the largest term is exp(0),
                                            # so a row cannot underflow to all zeros when
                                            # sigma is small; the objective terms are the same
                                            mx = r[0] + l[0]
                                            for j in range(1, K):
                                                mx = max(mx, r[j] + l[j])
                                            norm = 0
                                            ks = 0
                                            es = 0
                                            for j in range(K):
                                                a = r[j] - mx + l[j]
                                                x = exp(a)
                                                norm = norm + x
                                                ks = ks + x * (c - r[j])
                                                es = es + x * a
                                                r[j] = x
                                            inv = <float> 1 / norm
                                            kms = kms + ks * inv * cinv
                                            ens = ens + es * inv - log(norm)
                                            for j in range(K):
                                                r[j] = r[j] * inv
                                            for j in range(K):
                                                op[j] = op[j] + r[j]
                                    if tpass:
                                        if h16:
                                            pp = pb + <size_t> (r0 - s) * d
                                        else:
                                            pp = &P[r0, 0]
                                        mm_sum(kl, pp, rr, m, d, K, Kp, &Tslot[g, slot * asz])
                                    r0 = r1
                                acc[g, 0] += kms
                                acc[g, 1] += ens
                                mm_sum(kl, zp, rb, n, d, K, Kp, &Yacc[g, 0])
                                if last:
                                    # ---- the correction of this chunk: Z = P - R W[batch],
                                    # from the caller's own rows if this is the result
                                    if not h16:
                                        memcpy(z2, &P[s, 0], <size_t> n * d * sizeof(float))
                                    elif final:
                                        for i in range(s, e):
                                            if i + 8 < e:
                                                prefetch_row(base, step, dbl, order[i + 8], d)
                                            fetch_row(base, step, dbl, order[i], d, z2 + <size_t> (i - s) * d)
                                    else:
                                        half_to_float(z2, &Ph[s, 0], <size_t> n * d)
                                    r0 = s
                                    while r0 < e:
                                        bb = lab[r0]
                                        r1 = r0 + 1
                                        while r1 < e and lab[r1] == bb:
                                            r1 = r1 + 1
                                        mm_apply(kl, z2 + <size_t> (r0 - s) * d, rb + <size_t> (r0 - s) * Kp,
                                                 r1 - r0, d, K, Kp, &W[bb, 0, 0])
                                        r0 = r1
                                    if final:
                                        for i in range(s, e):
                                            memcpy(&out[order[i], 0], z2 + <size_t> (i - s) * d,
                                                   <size_t> d * sizeof(float))
                                    else:
                                        # normalised, it is the next iteration's Z; its
                                        # sums R^T Z start that iteration's clustering
                                        for i in range(n):
                                            r = z2 + <size_t> i * d
                                            norm = 0
                                            for j in range(d):
                                                norm = norm + r[j] * r[j]
                                            norm = inv_norm(norm)
                                            for j in range(d):
                                                r[j] = r[j] * norm
                                        if h16:
                                            # (summed as stored)
                                            float_to_half(&Zh[s, 0], z2, <size_t> n * d)
                                            half_to_float(z2, &Zh[s, 0], <size_t> n * d)
                                        mm_sum(kl, z2, rb, n, d, K, Kp, &Ynew[g, 0])
                                        if h16:
                                            pass
                                        elif stream:
                                            stream_copy(&Z[s, 0], z2, <size_t> n * d)
                                        else:
                                            memcpy(&Z[s, 0], z2, <size_t> n * d * sizeof(float))
                        # ---- fold the block into O (the groups' first and last
                        # batches first), Ysum and Y
                        for b in prange(B, schedule='static'):
                            for i in range(ng):
                                if st[i, 0] == b:
                                    slot = 0
                                elif st[i, 1] == b:
                                    slot = 1
                                else:
                                    continue
                                for j in range(Kp):
                                    Ocur[b, j] += Oslot[i, slot * Kp + j]
                                if tpass:
                                    for j in range(asz):
                                        Tt[b, j] += Tslot[i, slot * asz + j]
                            for k in range(K):
                                O[b, k] += Ocur[b, k] - Oblk[q, b, k]
                                Oblk[q, b, k] = Ocur[b, k]
                        # the groups' sums R^T Z, added up into group 0's in group
                        # order, along the rows (contiguous; in parallel over the PCs)
                        for j in prange(d, schedule='static'):
                            for i in range(1, ng):
                                for k in range(K):
                                    Yacc[0, j * Kp + k] += Yacc[i, j * Kp + k]
                                if last and not final:
                                    for k in range(K):
                                        Ynew[0, j * Kp + k] += Ynew[i, j * Kp + k]
                        for k in prange(K, schedule='static'):
                            norm = 0
                            for j in range(d):
                                tot = Ysum[k, j] + Yacc[0, j * Kp + k] - Yblk[q, k, j]
                                Yblk[q, k, j] += tot - Ysum[k, j]
                                Ysum[k, j] = tot
                                norm = norm + tot * tot
                            if it > 0:
                                norm = inv_norm(norm)
                                for j in range(d):
                                    Y[k, j] = Ysum[k, j] * norm
                                    Yt[j, k] = c * Y[k, j]
                            if last and not final:
                                # from here on the block stands for its corrected cells
                                for j in range(d):
                                    Yblk[q, k, j] = Ynew[0, j * Kp + k]
                    blkobj[q, 0] = 0
                    blkobj[q, 1] = 0
                    for t in range(ng):
                        blkobj[q, 0] += acc[t, 0]
                        blkobj[q, 1] += acc[t, 1]
                    tn = omp_get_wtime(); tm[2] += tn - tl; tl = tn

                if it == 0:
                    # the blocks not visited are taken to look like those that were
                    # (every block is a random sample of the cells)
                    ndone = min(N, nq * bs)
                    for q2 in range(nq, nblk):
                        f = <float> (min(N, (q2 + 1) * bs) - q2 * bs) / <float> ndone
                        for b in range(B):
                            for k in range(K):
                                Oblk[q2, b, k] = O[b, k] * f
                        for k in range(K):
                            for j in range(d):
                                Yblk[q2, k, j] = Ysum[k, j] * f
                        blkobj[q2, 0] = 0
                        blkobj[q2, 1] = 0
                        for q in range(nq):
                            blkobj[q2, 0] += blkobj[q, 0] * f
                            blkobj[q2, 1] += blkobj[q, 1] * f
                    f = <float> N / <float> ndone
                    for b in range(B):
                        for k in range(K):
                            O[b, k] *= f
                    for k in range(K):
                        norm = 0
                        for j in range(d):
                            Ysum[k, j] *= f
                            norm = norm + Ysum[k, j] * Ysum[k, j]
                        norm = inv_norm(norm)
                        for j in range(d):
                            Y[k, j] = Ysum[k, j] * norm
                            Yt[j, k] = c * Y[k, j]

                # ---- the objective after this pass
                obj = 0
                for q in range(nblk):
                    obj += 2 * blkobj[q, 0] + sigma * blkobj[q, 1]
                for k in range(K):
                    cs[k] = 0
                for b in range(B):
                    for k in range(K):
                        cs[k] += O[b, k]
                for b in range(B):
                    obj += sigma * th[b] * diversity_row(&O[b, 0], &cs[0], Prb[b], K)
                tn = omp_get_wtime(); tm[3] += tn - tl; tl = tn
                if not finite64(obj):
                    # (a numerical failure: the caller raises rather than
                    # return what is in `out`)
                    nonfinite = 1
                    break
                if not tpass:
                    # `prev`: after the initial assignment, then after each
                    # iteration's last pass
                    if it == 0 or last:
                        prev = obj
                    continue
                # ---- Converged? Asked here, one pass before the iteration's end,
                # because the last pass has to know whether it writes the result:
                # the objective after this pass against the one at the end of the
                # previous iteration.
                if verbose:
                    with gil:
                        print(f'iteration {it}: objective = {obj:.2f}')
                conv = prev - obj < tol * abs(prev)
                final = conv or it == max_iter
                # ---- the ridge fit, from this pass's sums: W[b] = R_b^T P_b ...
                for b in prange(B, schedule='static', num_threads=T, use_threads_if=big):
                    for k in range(K):
                        for j in range(d):
                            W[b, k, j] = Tt[b, j * Kp + k]
                for k in prange(K, schedule='static', num_threads=T, use_threads_if=big):
                    for j in range(d):
                        icpt[k, j] = 0
                    norm = 0
                    for b in range(B):
                        if O[b, k] >= <float> 1e-5 * Nb[b]:
                            lam = alpha * Prb[b] * cs[k]
                            f = lam / (O[b, k] + lam)
                            norm = norm + f * O[b, k]
                            for j in range(d):
                                icpt[k, j] += f * W[b, k, j]
                    if norm > 0:
                        norm = <float> 1 / norm
                        for j in range(d):
                            icpt[k, j] *= norm
                for b in prange(B, schedule='static', num_threads=T, use_threads_if=big):
                    for k in range(K):
                        if O[b, k] < <float> 1e-5 * Nb[b]:
                            for j in range(d):
                                W[b, k, j] = 0
                        else:
                            f = <float> 1 / (O[b, k] + alpha * Prb[b] * cs[k])
                            for j in range(d):
                                W[b, k, j] = f * (W[b, k, j] - O[b, k] * icpt[k, j])
                tn = omp_get_wtime(); tm[4] += tn - tl; tl = tn

            if nonfinite:
                break
            if it == 0:
                continue
            if final:
                break
            # restart the clustering on the corrected Z: Ysum, Y from the block sums
            for k in range(K):
                norm = 0
                for j in range(d):
                    tot = 0
                    for q in range(nblk):
                        tot = tot + Yblk[q, k, j]
                    Ysum[k, j] = tot
                    norm = norm + tot * tot
                norm = inv_norm(norm)
                for j in range(d):
                    Y[k, j] = Ysum[k, j] * norm
                    Yt[j, k] = c * Y[k, j]
    return min(it, max_iter), bool(conv), not nonfinite
