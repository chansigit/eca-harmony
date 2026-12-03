# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
"""
A second CPU implementation of the same Harmony model, laid out like the GPU
version (gpu/harmony_gpu.cu) rather than like brisc (brisc_kernel.pyx):

- The cells are physically reordered once into "block order": a random
  permutation cut into blocks, each block sorted by batch. `P` (raw PCs), `Z`
  (normalised) and `R` (soft assignments) are stored in that order, so the
  clustering and the correction read and write memory sequentially instead
  of gathering one random row per cell.
- A block's diversity penalty is computed once per block, from the counts
  without that block's own cells (brisc: once per chunk of ~256 cells, without
  that chunk's cells).
- The centroids are updated after every block.
- After the first Harmony iteration the soft assignments are carried over to
  the next one (as the original Harmony does) instead of being recomputed
  from the centroids.

- The soft assignments `R` are only written to memory on the last clustering
  pass of a Harmony iteration (earlier passes need just their per-block sums),
  and the per-batch sums the correction needs are accumulated in that same
  pass, while each chunk of `R` is still in cache. At a few hundred thousand
  cells and more the run time is set by memory traffic, not arithmetic.

Results are repeatable for a given seed and number of threads.
"""
from cython.parallel cimport parallel, prange, threadid
from libc.stdlib cimport malloc, free
from libc.string cimport memcmp, memcpy, memset
from libcpp.cmath cimport exp, log, sqrt, abs
from libcpp.unordered_map cimport unordered_map
from libcpp.vector cimport vector
from cpython.ref cimport PyObject
from cython.operator cimport dereference as deref
from scipy.linalg.cython_blas cimport sgemm
from openmp cimport omp_get_wtime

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
    // float16 <-> float32, for precision='half' (Z and R stored as float16)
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
    // rows of K floats, ld floats apart in src, to a dense destination
    static inline void stream_rows(float* dst, const float* src, size_t rows, size_t K, size_t ld) {
    #if defined(__AVX__)
        for (size_t r = 0; r < rows; r++, dst += K, src += ld) {
            size_t i = 0;
            while (i < K && ((uintptr_t)(dst + i) & 31)) { dst[i] = src[i]; i++; }
            for (; i + 8 <= K; i += 8) _mm256_stream_ps(dst + i, _mm256_loadu_ps(src + i));
            for (; i < K; i++) dst[i] = src[i];
        }
        _mm_sfence();
    #else
        for (size_t r = 0; r < rows; r++) memcpy(dst + r * K, src + r * ld, K * sizeof(float));
    #endif
    }
    // dense rows of K float16 to rows ld floats apart
    static inline void half_rows(float* dst, size_t ld, const uint16_t* src, size_t rows, size_t K) {
        if (ld == K) half_to_float(dst, src, rows * K);
        else for (size_t r = 0; r < rows; r++) half_to_float(dst + r * ld, src + r * K, K);
    }
    """
    void stream_copy(float* dst, const float* src, size_t n)
    void stream_rows(float* dst, const float* src, size_t rows, size_t K, size_t ld)
    void half_rows(float* dst, size_t ld, const unsigned short* src, size_t rows, size_t K)
    void half_to_float(float* dst, const unsigned short* src, size_t n)
    void float_to_half(unsigned short* dst, const float* src, size_t n)
    int FAST_HAVE_F16C


cdef extern from "gemm_kernels.h" nogil:
    int gk_level()
    int gk_pad(int level, int K)
    void gk_dot(int level, const float* Z, long n, int d, const float* Yt, int Kp,
                float* out, long ldo, int K)
    void gk_sum(int level, const float* X, const float* R, long ldr, long n, int d, int K,
                float* At, int Kp)
    void gk_apply(int level, float* Z, const float* R, long ldr, long n, int d, int K,
                  const float* W, long ldw)


# Which matrix kernels `run()` uses. 'auto': the hand-written ones of
# gemm_kernels.h, AVX-512 or AVX2 as the CPU allows, and the BLAS on other
# machines; 'avx2': the AVX2 ones even where AVX-512 is there; 'blas': always
# the BLAS. The environment variable ECA_HARMONY_KERNELS overrides this.
kernels = 'auto'
# per-thread accumulators of the correction's sums are used up to this size
fuse_limit_mb = 512


def kernel_level():
    """The kernels `run()` uses here: 2 = AVX-512, 1 = AVX2, 0 = the BLAS."""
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


def half_supported():
    """Whether this build can store Z and R as float16 (needs the F16C instructions)."""
    return bool(FAST_HAVE_F16C)


cdef inline unsigned long long mix(unsigned long long z) noexcept nogil:
    z = (z ^ (z >> 30)) * <unsigned long long> 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * <unsigned long long> 0x94D049BB133111EB
    return z ^ (z >> 31)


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
                if x is None or (isinstance(x, float) and _py_isnan(x)):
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


def prepare(const float[:, ::1] PCs, const int[::1] batch, const int B,
            const int bs, const unsigned long long seed, int[::1] order,
            int[::1] lab, float[:, ::1] P, float[:, ::1] Z,
            unsigned short[:, ::1] Zh, const bint h16, const int num_threads):
    """
    Build the block order (`order[p]` = original index of the cell at position
    `p`, `lab[p]` = its batch) and fill `P` (PCs) and the row-normalised PCs
    (`Z`, or `Zh` as float16 if `h16`) in that order. Returns 0, or 1 if a row
    of PCs is all zero or not finite.
    """
    cdef int N = PCs.shape[0], d = PCs.shape[1]
    cdef int nblk = (N + bs - 1) / bs
    cdef int i, j, p, q, s, e, b, k, bad = 0, half = 1
    cdef unsigned long long key = mix(seed * <unsigned long long> 0x2545F4914F6CDD1D + 1234567)
    cdef float norm, v
    cdef int* perm = <int*> malloc(<size_t> N * sizeof(int))
    cdef int* cur
    cdef float* row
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
        with parallel(num_threads=num_threads):
            row = <float*> malloc(<size_t> d * sizeof(float))
            for p in prange(N, schedule='static'):
                k = order[p]
                norm = 0
                for j in range(d):
                    v = PCs[k, j]
                    P[p, j] = v
                    norm = norm + v * v
                if not (norm > 0 and norm < <float> 3e38):
                    bad |= 1
                norm = <float> 1 / sqrt(norm)
                if h16:
                    for j in range(d):
                        row[j] = P[p, j] * norm
                    float_to_half(&Zh[p, 0], row, d)
                else:
                    for j in range(d):
                        Z[p, j] = P[p, j] * norm
            free(row)
    free(perm)
    return bad


def run(const float[:, ::1] P, float[:, ::1] Z, float[:, ::1] R,
        unsigned short[:, ::1] Zh, unsigned short[:, ::1] Rh, const bint h16,
        const int[::1] order, const int[::1] lab, float[:, ::1] Y,
        float[:, ::1] out, const int B, const int bs, const int max_iter,
        const int n_clust, const float tol, const float theta,
        const float tau, const float alpha, const float sigma,
        const int num_threads, const bint verbose, double[::1] tm):
    """
    Harmony on the block-ordered arrays from `prepare()`; `Y` holds the
    k-means centroids on entry. Writes the corrected PCs to `out` in the
    original cell order. Returns (iterations, converged).
    """
    # with `h16`, Z and R live in Zh / Rh as float16 and are converted a chunk
    # at a time, in cache; the arithmetic is float32 either way
    cdef int N = P.shape[0], d = P.shape[1], K = Y.shape[0]
    cdef int nblk = (N + bs - 1) / bs, T = num_threads
    cdef int CH = max(32, min(256, bs / (4 * T)))
    # With the hand-written kernels (gemm_kernels.h; kl = 2 for AVX-512, 1 for
    # AVX2, 0 for none): a thread's chunk of R has its rows padded to Kp floats,
    # so that they start on vector boundaries; Yt = (2 / sigma) Y^T; and the
    # sums R^T Z, R^T P are accumulated transposed, as [PC, cluster]. The AVX2
    # kernels read up to 7 floats past the end of a row of R or W (see there),
    # hence the spare batch in W and the detours for the last row of R below.
    cdef int kl = kernel_level()
    cdef bint hk = kl > 0
    cdef int Kp = gk_pad(kl, K)
    cdef int ldr = Kp if hk else K        # row stride of Rbuf
    cdef int ya = 1 if hk else d          # [k, j] of an accumulator is at
    cdef int yb = Kp if hk else 1         # k * ya + j * yb
    cdef int asz = d * Kp if hk else K * d
    cdef int lr
    cdef float c = <float> 2 / sigma, one = 1, zero = 0, neg1 = -1, cinv = sigma / 2
    cdef char tN = b'N', tT = b'T'
    cdef int i, j, k, b, q, t, s, e, n, s0, e0, nch, ci, it = 0, phase, want, \
        conv = 0, final = 0, ch, r0, r1, bb, ntasks, nparts, tk, sg, rows, part, \
        last_part, nseg, last, hi
    cdef float norm, inv, a, x, ks, es, kms, ens, tot, lam, f, o, ex, cs_k, v, beta, mx
    cdef double obj = 0, prev = 0, dkm, den, ddiv, tl = omp_get_wtime(), tn
    cdef float* r
    cdef float* l
    cdef float* op
    cdef float* target
    cdef float* rb
    cdef float* zb
    cdef float* zp
    cdef float* rp
    cdef unsigned short* hb
    cdef int m
    cdef int SEG = 4096, PART = 65536
    # starting a parallel region costs ~0.1 ms, more than the small loops over
    # (batches x clusters) take unless there are many batches
    cdef bint big = <long long> B * K > 30000
    # R and Z are written with non-temporal stores when they are far too big
    # for the cache anyway
    cdef bint stream = <long long> N * K * 4 > (<long long> 64 << 20)
    # Accumulate the correction's per-batch sums T[b] = R_b^T P_b during the
    # last clustering pass, in per-thread accumulators (first touched rows
    # only; see `rng`), unless those would be too large (very many batches)
    cdef bint fuse = <long long> T * B * K * d * 4 <= (<long long> fuse_limit_mb << 20)

    cdef float[:, ::1] O = np.zeros((B, K), np.float32)
    cdef float[:, :, ::1] Oblk = np.zeros((nblk, B, K), np.float32)
    cdef float[:, :, ::1] Oacc = np.zeros((T, B, K), np.float32)
    cdef float[:, ::1] Lg = np.zeros((B, K), np.float32)
    cdef float[:, ::1] Ysum = np.zeros((K, d), np.float32)
    cdef float[:, :, ::1] Yblk = np.zeros((nblk, K, d), np.float32)
    cdef float[:, ::1] Yacc = np.zeros((T, asz), np.float32)
    cdef float[:, ::1] Yt = _aligned((d, Kp), zero=True)
    cdef float[:, :, ::1] W = np.zeros((B + 1, K, d), np.float32)
    cdef float[:, ::1] icpt = np.zeros((K, d), np.float32)
    cdef float[::1] cs = np.zeros(K, np.float32)
    cdef float[::1] Nb = np.zeros(B, np.float32)
    cdef float[::1] Prb = np.zeros(B, np.float32)
    cdef float[::1] th = np.zeros(B, np.float32)
    cdef double[:, ::1] acc = np.zeros((T, 8), np.float64)   # per-thread k-means / entropy sums
    cdef double[:, ::1] blkobj = np.zeros((nblk, 2), np.float64)
    cdef int[:, ::1] rstart = np.zeros((nblk, B + 1), np.int32)
    cdef vector[int] seg_s, seg_e, task_first, task_batch, task_part
    cdef float[:, :, ::1] Tpart
    # a thread's chunk of R. Zeroed: the AVX2 kernels read the padding of its
    # rows, which nothing writes (and stray denormals there cost dearly)
    cdef float[:, ::1] Rbuf = _aligned((T, CH * ldr), zero=True)
    cdef float[:, ::1] Zbuf = np.empty((T, CH * d), np.float32)   # ... and of Z
    cdef unsigned short[:, ::1] Hbuf = np.empty((T, CH * K if h16 else 1), np.uint16)
    cdef float[:, :, ::1] Tacc = np.zeros((T if fuse else 1, B if fuse else 1, asz), np.float32)
    # rng[t] = (first, last) batch thread t has seen in the current block. A
    # thread's chunks are contiguous and the block is sorted by batch, so these
    # are the only rows of its accumulators that are set (and need folding).
    cdef int[:, ::1] rng = np.zeros((T, 16), np.int32)

    with nogil:
        # ---- batch sizes, run boundaries (rstart[q, b] = first position of batch b in block q)
        for q in prange(nblk, schedule='static', num_threads=T):
            s0 = q * bs
            e0 = min(N, s0 + bs)
            for i in range(s0, e0):
                rstart[q, lab[i] + 1] += 1
            rstart[q, 0] = s0
            for b in range(B):
                rstart[q, b + 1] += rstart[q, b]
        for b in range(B):
            tot = 0
            for q in range(nblk):
                tot = tot + (rstart[q, b + 1] - rstart[q, b])
            Nb[b] = tot
            Prb[b] = tot / N
            if tau > 0:
                a = tot / (K * tau)
                th[b] = theta * (<float> 1 - exp(-a * a))
            else:
                th[b] = theta
        # ---- tasks of the first correction pass: each batch's cells, cut into
        # segments (one gemm each) and grouped into parts of ~PART cells. A batch
        # with one part accumulates straight into W[b]; others via Tpart.
        nparts = 0
        for b in range(B):
            rows = 0
            last_part = -1
            for q in range(nblk):
                s = rstart[q, b]
                e = rstart[q, b + 1]
                while s < e:
                    n = min(SEG, e - s)
                    part = rows / PART
                    if part != last_part:
                        task_first.push_back(<int> seg_s.size())
                        task_batch.push_back(b)
                        task_part.push_back(-1)
                        last_part = part
                    seg_s.push_back(s)
                    seg_e.push_back(s + n)
                    rows += n
                    s += n
            if last_part > 0:  # more than one part: give each a slot in Tpart
                for i in range(last_part + 1):
                    task_part[<int> task_part.size() - 1 - i] = nparts + last_part - i
                nparts += last_part + 1
        ntasks = <int> task_first.size()
        task_first.push_back(<int> seg_s.size())
    Tpart = np.zeros((max(nparts, 1), K, d), np.float32)

    tn = omp_get_wtime(); tm[0] += tn - tl; tl = tn
    with nogil:
        # phase 0: initial soft assignments from the k-means centroids (no
        # diversity penalty, Y fixed); phase >= 1: Harmony iterations
        for i in range(K):
            norm = 0
            for j in range(d):
                norm = norm + Y[i, j] * Y[i, j]
            norm = <float> 1 / sqrt(norm)
            for j in range(d):
                Y[i, j] = Y[i, j] * norm
                Yt[j, i] = c * Y[i, j]
        for it in range(0, max_iter + 1):
            for ci in range(1 if it == 0 else n_clust):
                want = it == 0 or ci == n_clust - 1
                for q in range(nblk):
                    s0 = q * bs
                    e0 = min(N, s0 + bs)
                    nch = (e0 - s0 + CH - 1) / CH
                    if it > 0:
                        # log diversity penalty for this block, from the counts
                        # without the block's own cells
                        for k in prange(K, schedule='static', num_threads=T,
                                        use_threads_if=big):
                            cs_k = 0
                            for b in range(B):
                                cs_k = cs_k + max(O[b, k] - Oblk[q, b, k], <float> 0)
                            for b in range(B):
                                o = max(O[b, k] - Oblk[q, b, k], <float> 0)
                                ex = Prb[b] * cs_k
                                Lg[b, k] = th[b] * log((ex + <float> 1) / (o + ex + <float> 1))
                    tn = omp_get_wtime(); tm[1] += tn - tl; tl = tn
                    last = it > 0 and ci == n_clust - 1
                    if last and fuse and q == 0:
                        memset(&W[0, 0, 0], 0, <size_t> B * K * d * sizeof(float))
                    with parallel(num_threads=T):
                        t = threadid()
                        memset(&Yacc[t, 0], 0, <size_t> asz * sizeof(float))
                        acc[t, 0] = 0
                        acc[t, 1] = 0
                        rng[t, 0] = B
                        rng[t, 1] = -1
                        rb = &Rbuf[t, 0]
                        zb = &Zbuf[t, 0]
                        hb = &Hbuf[t, 0]
                        for ch in prange(nch, schedule='static'):
                            s = s0 + ch * CH
                            e = min(e0, s + CH)
                            n = e - s
                            if h16:
                                half_to_float(zb, &Zh[s, 0], <size_t> n * d)
                                zp = zb
                            else:
                                zp = &Z[s, 0]
                            # chunk of R = (2 / sigma) Z Y^T, then in place to the soft assignments
                            if hk:
                                gk_dot(kl, zp, n, d, &Yt[0, 0], Kp, rb, ldr, K)
                            else:
                                sgemm(&tT, &tN, &K, &n, &d, &c, &Y[0, 0], &d, zp, &d,
                                      &zero, rb, &K)
                            kms = 0
                            ens = 0
                            for i in range(s, e):
                                bb = lab[i]
                                if bb > rng[t, 1]:  # first cell of a batch for this thread
                                    hi = rng[t, 1]
                                    if hi < 0:
                                        rng[t, 0] = bb
                                        hi = bb - 1
                                    memset(&Oacc[t, hi + 1, 0], 0, <size_t> (bb - hi) * K * sizeof(float))
                                    if last and fuse:
                                        memset(&Tacc[t, hi + 1, 0], 0,
                                               <size_t> (bb - hi) * asz * sizeof(float))
                                    rng[t, 1] = bb
                                r = rb + <size_t> (i - s) * ldr
                                l = &Lg[bb, 0]
                                op = &Oacc[t, bb, 0]
                                # exponents relative to the cell's largest one
                                # (not to 2 / sigma): the largest term is exp(0),
                                # so a row cannot underflow to all zeros when
                                # sigma is small; the objective terms are the same
                                mx = r[0] + l[0]
                                for j in range(1, K):
                                    mx = max(mx, r[j] + l[j])
                                norm = 0
                                if want:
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
                                else:
                                    for j in range(K):
                                        x = exp(r[j] - mx + l[j])
                                        norm = norm + x
                                        r[j] = x
                                    inv = <float> 1 / norm
                                for j in range(K):
                                    r[j] = r[j] * inv
                                if last and h16:
                                    # what is stored is what is counted
                                    float_to_half(hb + <size_t> (i - s) * K, r, K)
                                    half_to_float(r, hb + <size_t> (i - s) * K, K)
                                for j in range(K):
                                    op[j] = op[j] + r[j]
                            if hk:
                                gk_sum(kl, zp, rb, ldr, n, d, K, &Yacc[t, 0], Kp)
                            else:
                                sgemm(&tN, &tT, &d, &K, &n, &one, zp, &d, rb, &K,
                                      &one, &Yacc[t, 0], &d)
                            acc[t, 0] += kms
                            acc[t, 1] += ens
                            if last:
                                # R is final for this Harmony iteration: keep it, and
                                # add this chunk to the correction's sums T[batch]
                                if fuse:
                                    r0 = s
                                    while r0 < e:
                                        bb = lab[r0]
                                        r1 = r0 + 1
                                        while r1 < e and lab[r1] == bb:
                                            r1 = r1 + 1
                                        n = r1 - r0
                                        if hk:
                                            gk_sum(kl, &P[r0, 0], rb + <size_t> (r0 - s) * ldr, ldr,
                                                   n, d, K, &Tacc[t, bb, 0], Kp)
                                        else:
                                            sgemm(&tN, &tT, &d, &K, &n, &one, <float*> &P[r0, 0], &d,
                                                  rb + <size_t> (r0 - s) * K, &K, &one,
                                                  &Tacc[t, bb, 0], &d)
                                        r0 = r1
                                if h16:
                                    memcpy(&Rh[s, 0], hb, <size_t> (e - s) * K * sizeof(unsigned short))
                                elif ldr != K:
                                    if stream:
                                        stream_rows(&R[s, 0], rb, e - s, K, ldr)
                                    else:
                                        for i in range(e - s):
                                            memcpy(&R[s + i, 0], rb + <size_t> i * ldr,
                                                   <size_t> K * sizeof(float))
                                elif stream:
                                    stream_copy(&R[s, 0], rb, <size_t> (e - s) * K)
                                else:
                                    memcpy(&R[s, 0], rb, <size_t> (e - s) * K * sizeof(float))
                        # fold the block's new contributions into O, Ysum (and Y), in
                        # parallel: the accumulators sit in the other threads' caches
                        for b in prange(B, schedule='static'):
                            for k in range(K):
                                tot = 0
                                for i in range(T):
                                    if rng[i, 0] <= b and b <= rng[i, 1]:
                                        tot = tot + Oacc[i, b, k]
                                O[b, k] += tot - Oblk[q, b, k]
                                Oblk[q, b, k] = tot
                            if last and fuse:
                                for i in range(T):
                                    if rng[i, 0] <= b and b <= rng[i, 1]:
                                        for k in range(K):
                                            for j in range(d):
                                                W[b, k, j] += Tacc[i, b, k * ya + j * yb]
                        for k in prange(K, schedule='static'):
                            norm = 0
                            for j in range(d):
                                tot = 0
                                for i in range(T):
                                    tot = tot + Yacc[i, k * ya + j * yb]
                                tot = Ysum[k, j] + tot - Yblk[q, k, j]
                                Yblk[q, k, j] += tot - Ysum[k, j]
                                Ysum[k, j] = tot
                                norm = norm + tot * tot
                            if it > 0 or q == nblk - 1:
                                norm = <float> 1 / sqrt(norm)
                                for j in range(d):
                                    Y[k, j] = Ysum[k, j] * norm
                                    Yt[j, k] = c * Y[k, j]
                    tn = omp_get_wtime(); tm[2] += tn - tl; tl = tn
                    if want:
                        blkobj[q, 0] = 0
                        blkobj[q, 1] = 0
                        for t in range(T):
                            blkobj[q, 0] += acc[t, 0]
                            blkobj[q, 1] += acc[t, 1]


            tn = omp_get_wtime(); tm[3] += tn - tl; tl = tn
            # ---- objective
            dkm = 0
            den = 0
            ddiv = 0
            for q in range(nblk):
                dkm += blkobj[q, 0]
                den += blkobj[q, 1]
            for k in range(K):
                cs_k = 0
                for b in range(B):
                    cs_k = cs_k + O[b, k]
                cs[k] = cs_k
                for b in range(B):
                    ex = Prb[b] * cs_k
                    ddiv += th[b] * O[b, k] * log((O[b, k] + ex + <float> 1) / (ex + <float> 1))
            obj = 2 * dkm + sigma * den + sigma * ddiv
            if verbose:
                with gil:
                    print(f'iteration {it}: objective = {obj:.2f}')
            if it == 0:
                prev = obj
                continue
            conv = prev - obj < tol * abs(prev)
            final = conv or it == max_iter

            tn = omp_get_wtime(); tm[4] += tn - tl; tl = tn
            # ---- ridge correction. Pass 1: W[b] = sum over batch b's cells of R_i (x) P_i
            if not fuse:
                for tk in prange(ntasks, schedule='dynamic', num_threads=T):
                    b = task_batch[tk]
                    target = &W[b, 0, 0] if task_part[tk] < 0 else &Tpart[task_part[tk], 0, 0]
                    if hk:
                        # into the thread's (idle) transposed accumulator, then to the target
                        op = &Yacc[threadid(), 0]
                        memset(op, 0, <size_t> asz * sizeof(float))
                    for sg in range(task_first[tk], task_first[tk + 1]):
                        s = seg_s[sg]
                        n = seg_e[sg] - s
                        beta = 0 if sg == task_first[tk] else 1
                        if h16:
                            rb = &Rbuf[threadid(), 0]
                            r0 = s
                            while r0 < seg_e[sg]:
                                m = min(CH, seg_e[sg] - r0)
                                half_rows(rb, ldr, &Rh[r0, 0], m, K)
                                if hk:
                                    gk_sum(kl, &P[r0, 0], rb, ldr, m, d, K, op, Kp)
                                else:
                                    sgemm(&tN, &tT, &d, &K, &m, &one, <float*> &P[r0, 0], &d, rb, &K,
                                          &beta, target, &d)
                                beta = 1
                                r0 = r0 + m
                        elif hk:
                            if kl == 1 and s + n == N:
                                # the last row of R goes through the padded buffer
                                n = n - 1
                                rb = &Rbuf[threadid(), 0]
                                memcpy(rb, &R[N - 1, 0], <size_t> K * sizeof(float))
                                gk_sum(kl, &P[N - 1, 0], rb, ldr, 1, d, K, op, Kp)
                            gk_sum(kl, &P[s, 0], &R[s, 0], K, n, d, K, op, Kp)
                        else:
                            sgemm(&tN, &tT, &d, &K, &n, &one, <float*> &P[s, 0], &d, &R[s, 0], &K,
                                  &beta, target, &d)
                    if hk:
                        for k in range(K):
                            for j in range(d):
                                target[k * d + j] = op[j * Kp + k]
                tn = omp_get_wtime(); tm[5] += tn - tl; tl = tn
                for tk in range(ntasks):
                    if task_part[tk] >= 0:
                        b = task_batch[tk]
                        if tk == 0 or task_batch[tk - 1] != b:
                            for k in range(K):
                                for j in range(d):
                                    W[b, k, j] = 0
                        for k in range(K):
                            for j in range(d):
                                W[b, k, j] += Tpart[task_part[tk], k, j]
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
            tn = omp_get_wtime(); tm[6] += tn - tl; tl = tn
            # Pass 2: Z = P - R W[batch], block by block; normalised, and with each
            # block's R^T Z for the next round of clustering, unless this is the end
            for q in range(nblk):
                s0 = q * bs
                e0 = min(N, s0 + bs)
                nch = (e0 - s0 + CH - 1) / CH
                with parallel(num_threads=T):
                    t = threadid()
                    memset(&Yacc[t, 0], 0, <size_t> asz * sizeof(float))
                    zb = &Zbuf[t, 0]
                    rb = &Rbuf[t, 0]
                    for ch in prange(nch, schedule='static'):
                        s = s0 + ch * CH
                        e = min(e0, s + CH)
                        memcpy(zb, &P[s, 0], <size_t> (e - s) * d * sizeof(float))
                        if h16:
                            half_rows(rb, ldr, &Rh[s, 0], e - s, K)
                            rp = rb
                            lr = ldr
                        elif kl == 1 and e == N:
                            for i in range(e - s):
                                memcpy(rb + <size_t> i * ldr, &R[s + i, 0], <size_t> K * sizeof(float))
                            rp = rb
                            lr = ldr
                        else:
                            rp = &R[s, 0]
                            lr = K
                        r0 = s
                        while r0 < e:
                            bb = lab[r0]
                            r1 = r0 + 1
                            while r1 < e and lab[r1] == bb:
                                r1 = r1 + 1
                            n = r1 - r0
                            if hk:
                                gk_apply(kl, zb + <size_t> (r0 - s) * d, rp + <size_t> (r0 - s) * lr, lr,
                                         n, d, K, &W[bb, 0, 0], d)
                            else:
                                sgemm(&tN, &tN, &d, &n, &K, &neg1, &W[bb, 0, 0], &d,
                                      rp + <size_t> (r0 - s) * K, &K, &one, zb + <size_t> (r0 - s) * d, &d)
                            r0 = r1
                        if final:
                            for i in range(s, e):
                                memcpy(&out[order[i], 0], zb + <size_t> (i - s) * d,
                                       <size_t> d * sizeof(float))
                        else:
                            for i in range(e - s):
                                r = zb + <size_t> i * d
                                norm = 0
                                for j in range(d):
                                    norm = norm + r[j] * r[j]
                                norm = <float> 1 / sqrt(norm)
                                for j in range(d):
                                    r[j] = r[j] * norm
                            n = e - s
                            if h16:
                                float_to_half(&Zh[s, 0], zb, <size_t> n * d)
                                half_to_float(zb, &Zh[s, 0], <size_t> n * d)
                            if hk:
                                gk_sum(kl, zb, rp, lr, n, d, K, &Yacc[t, 0], Kp)
                            else:
                                sgemm(&tN, &tT, &d, &K, &n, &one, zb, &d, rp, &K,
                                      &one, &Yacc[t, 0], &d)
                            if h16:
                                pass
                            elif stream:
                                stream_copy(&Z[s, 0], zb, <size_t> n * d)
                            else:
                                memcpy(&Z[s, 0], zb, <size_t> n * d * sizeof(float))
                    if not final:
                        for k in prange(K, schedule='static'):
                            for j in range(d):
                                tot = 0
                                for i in range(T):
                                    tot = tot + Yacc[i, k * ya + j * yb]
                                Yblk[q, k, j] = tot
            tn = omp_get_wtime(); tm[7] += tn - tl; tl = tn
            if final:
                break
            # restart the clustering on the new Z: Ysum, Y from the block sums
            for k in range(K):
                norm = 0
                for j in range(d):
                    tot = 0
                    for q in range(nblk):
                        tot = tot + Yblk[q, k, j]
                    Ysum[k, j] = tot
                    norm = norm + tot * tot
                norm = <float> 1 / sqrt(norm)
                for j in range(d):
                    Y[k, j] = Ysum[k, j] * norm
                    Yt[j, k] = c * Y[k, j]
            prev = obj
    return min(it, max_iter), bool(conv)
